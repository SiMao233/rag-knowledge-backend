"""AI 工具注册表：把 Agent 配置的 tools 映射为 LangChain 工具。

设计约束：
- 工具实现收敛在本模块，业务模块不直接依赖 langchain；
- 工具通过工厂函数构造（闭包注入 config 上下文）；
- 工具名（函数名）必须与 AgentConfig.tools 里的字符串一致；
- 工具内部按需自开会话（AsyncSessionLocal）：流式对话场景下请求级会话已归还，
  工具不能依赖外部传入的会话，因此统一在调用时开短会话。

来源与引用编号（`cited`）：知识库检索工具用 `response_format="content_and_artifact"`，
把结构化来源放进 `ToolMessage.artifact`（**不发给模型**），文本仍按 `format_context` 呈现给模型。
两块结果共用调用方传入的 `cited` 计数器，保证 `[n]` 在**单次请求内全局唯一**：
预检索块占 1..k，模型后续调工具检索到的资料从 k+1 继续编号，正文角标不会二义。

空命中不返回空串，而是 `grounding.NO_EVIDENCE_TOOL_TEXT`：显式告诉模型「本轮没有资料」，
否则模型会把空返回理解为「不受约束」，转用自己的预训练知识作答（正是要堵的幻觉来源）。
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any
from uuid import UUID

from langchain_core.tools import tool
from loguru import logger

from app.common.enums import UsageCallType
from app.core.config import get_settings
from app.modules.ai.analytics import query as analytics_query
from app.modules.ai.analytics.registry import (
    AnalyticsError,
    AppliedFilters,
    ChartType,
    DimensionCode,
    MetricCode,
    SortOrder,
    StatusFilter,
    TimeRangeCode,
    build_filters,
    catalog_text,
    resolve_metrics,
    resolve_time_range,
)
from app.modules.ai.rag.grounding import NO_EVIDENCE_TOOL_TEXT
from app.modules.ai.tooling.registry import (
    BUSINESS_DATA_QUERY_TOOL,
    KNOWLEDGE_RETRIEVAL_TOOL,
    TOOL_REGISTRY,
    WEB_SEARCH_TOOL,
)
from app.modules.ai.tooling.runtime import ToolContext

# 工具工厂表：key 必须与 `TOOL_REGISTRY` 的 key 一致（一致性由测试守卫）。
# 工厂签名统一为 `(config, cited, tool_ctx) -> LangChain 工具`，用不到的入参忽略即可。
TOOL_FACTORIES: dict[str, Callable[[dict, dict, ToolContext | None], Any]] = {
    KNOWLEDGE_RETRIEVAL_TOOL: lambda config, cited, tool_ctx=None: _knowledge_retrieval_tool(
        config, cited
    ),
    WEB_SEARCH_TOOL: lambda config, cited, tool_ctx=None: _web_search_tool(),
    BUSINESS_DATA_QUERY_TOOL: lambda config, cited, tool_ctx=None: _business_data_query_tool(
        tool_ctx
    ),
}


def build_tools(
    config: dict,
    cited: dict[str, int] | None = None,
    tool_ctx: ToolContext | None = None,
) -> list:
    """根据 config.tools 构建 LangChain 工具列表（工具名与配置字符串一致）。

    `cited`：请求级的「已呈现给模型的资料条数」计数器（初值 `{"n": 0}`），
    由调用方（chat service）创建并同时用于预检索，使两处 `[n]` 编号首尾相接。
    不传则自建（单次调用场景，如未来的独立工具调用）。

    `tool_ctx`：请求级身份上下文（当前用户 / Agent），闭包注入给需要它的工具
    （目前只有 `business_data_query`）。**不传时数据查询工具会拒绝执行**（不越权），
    其余工具不受影响 —— 老调用点 `build_tools(config, cited)` 行为完全不变。
    """
    if cited is None:
        cited = {"n": 0}
    enabled = config.get("tools") or []
    seen: set[str] = set()
    tools: list = []
    for tool_name in enabled:
        if not tool_name or tool_name in seen:
            continue
        seen.add(tool_name)
        # 元数据以 TOOL_REGISTRY 为准（唯一来源），实现从 TOOL_FACTORIES 取
        if tool_name not in TOOL_REGISTRY:
            # 兼容现状：未知工具名不会报错，而是被静默忽略（写侧已做校验）。
            continue
        factory = TOOL_FACTORIES.get(tool_name)
        if factory is None:
            # 已注册但当前没有可执行实现；该不变式由测试守卫，运行时同样静默跳过。
            continue
        tools.append(factory(config, cited, tool_ctx))
    return tools


def _knowledge_retrieval_tool(config: dict, cited: dict[str, int]):
    """知识库检索：调用 retrieval 的检索 + 拼装（闭包注入 config 与 cited，每次调用自开短会话）。

    返回 `(参考资料文本, 来源列表)`：文本进模型上下文，来源进 `ToolMessage.artifact`，
    供 `steps[].sources` 落库与前端渲染来源卡片。
    """

    @tool(response_format="content_and_artifact")
    async def knowledge_retrieval(query: str) -> tuple[str, list[dict]]:
        """从 Agent 绑定的知识库中检索与问题相关的资料片段，返回参考资料文本；无结果返回空串。"""
        # 延迟导入：避免模块导入期的循环依赖
        from app.core.database import AsyncSessionLocal
        from app.modules.ai.rag.retrieval import build_sources, format_context, retrieve_hits

        async with AsyncSessionLocal() as db:
            hits = await retrieve_hits(db, config, query)
            # 空命中：显式告知「没有资料」，并保持编号计数不变（不占用 [n]）
            if not hits:
                return NO_EVIDENCE_TOOL_TEXT, []
            # 读改写必须紧邻（中间不得有 await）：asyncio 协作式调度下即为原子操作，
            # 故模型并发发起多次工具调用也不会拿到重复编号。
            start = cited["n"]
            cited["n"] += len(hits)
            return format_context(hits, start), build_sources(hits, start)

    return knowledge_retrieval


def _web_search_tool():
    """联网搜索工具（TODO：接入搜索服务后实现，如 Tavily / 阿里云百炼 / 博查）。"""

    @tool
    async def web_search(query: str) -> str:
        """联网搜索最新信息，返回搜索结果摘要（综合回答 + 标题/链接/摘要）。"""
        # TODO: 接入搜索服务（Tavily / 阿里云百炼 / 博查），当前为占位实现
        return "联网搜索功能尚未实现"

    return web_search


# ---- 业务数据分析（受控指标查询）----

# 能力关闭时的显式文案：不静默消失（静默会让模型以为可以查，转而去编造数字）
ANALYTICS_DISABLED_TEXT = (
    "业务数据分析能力当前未启用（ANALYTICS_ENABLED=false）。"
    "请直接说明该能力暂不可用，不要编造任何数据。"
)


async def _record_analytics_audit(
    *,
    user_id: UUID | None,
    agent_id: UUID | None,
    detail: dict,
    status: int,
    error_msg: str | None = None,
) -> None:
    """写一条数据查询审计（谁、在什么数据范围、查了什么指标）。

    旁路能力：独立短会话 + 失败仅记日志，绝不阻断对话（与用量落库同一纪律）。
    """
    # 延迟导入：与其它工具一致，避免模块导入期的顺序耦合
    from app.core.database import AsyncSessionLocal
    from app.middleware.authentication import UserContext
    from app.modules.system.operation_log.service import OperationLogService

    try:
        async with AsyncSessionLocal() as db:
            await OperationLogService(db).record(
                user=UserContext(user_id=user_id),
                module="ai",
                action="analyticsQuery",
                detail={"agentId": agent_id.hex if agent_id else None, **detail},
                status=status,
                error_msg=error_msg,
            )
    except Exception:  # noqa: BLE001 - 审计失败不得影响对话主流程
        logger.exception("数据查询审计写入失败 user_id={} agent_id={}", user_id, agent_id)


def _business_data_query_tool(tool_ctx: ToolContext | None):
    """平台运营数据查询：模型只能选指标 / 维度 / 时间范围，SQL 由受控构造器拼装。

    身份（`tool_ctx`）经**闭包**注入，与 `config` / `cited` 同一范式；数据范围在服务端解析，
    模型无法通过任何入参放大可见数据。无身份（测试运行）或超时 / 库异常都不放行。

    返回 `(渲染文本, result载荷)`：文本进模型上下文（摘要 + markdown 表格），结构化表格进
    `ToolMessage.artifact`（**不发给模型**），供 SSE `tool` 事件 / `done.steps` / 落库 / 历史读回
    渲染真实表格。失败路径 artifact 为空 dict（视为「无结构化结果」），文案与中断行为不变。
    """

    @tool(response_format="content_and_artifact")
    async def business_data_query(
        metric: MetricCode,
        dimension: DimensionCode,
        time_range: TimeRangeCode = TimeRangeCode.LAST_7D,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int | None = None,
        sort: SortOrder = SortOrder.DESC,
        chart: ChartType | None = None,
        metrics: list[MetricCode] | None = None,
        agent_name: str | None = None,
        model_code: str | None = None,
        organization_name: str | None = None,
        provider_code: str | None = None,
        username: str | None = None,
        status: StatusFilter | None = None,
        call_type: UsageCallType | None = None,
    ) -> tuple[str, dict]:
        """按指标与维度查询平台运营数据，返回可直接引用的分组结果表。

        指标 metric：ai_calls=模型调用次数、input_tokens=输入 Token、output_tokens=输出 Token、
        total_tokens=Token 总量、total_cost=调用成本（元）、error_count=失败调用次数。
        avg_latency_ms=平均延迟（毫秒；整组没有延迟数据时为 null，不是 0）、
        success_rate=成功率（百分比 0–100，两位小数）、cost_per_call=单次成本（元，六位小数）。
        注意：比率类指标先应用过滤再计算（例如 status=failed 时 success_rate 恒为 0）。
        metrics：**额外指标**（可选，最多 5 个），与 metric 一起构成多系列结果（主指标 metric 决定
        排序与默认展示权重）。重复的指标会被忽略（与 metric 相同、或 metrics 内部重复都只算一次），
        去重后超过 5 个会报错；只想要一个指标时不要传 metrics。
        维度 dimension：agent=按 Agent、model=按模型、organization=按组织、user=按用户、
        provider=按模型供应商、hour=按业务时区小时（桶名 YYYY-MM-DD HH:00）、
        day=按业务自然日、week=按业务周（桶名是该周周一）。
        时间维度固定取最近 N 个有数据的桶、再按时间正序展示，sort 对它们无效。
        时间范围：time_range 预设（today / yesterday / last_24h / last_7d / last_30d /
        this_month / last_month，默认 last_7d），或由 start_date / end_date 指定自然日区间
        （格式 YYYY-MM-DD，两端都含；提供后忽略 time_range）。last_24h 是**滚动窗口**：
        从当前时刻往前 24 小时（如 10-13 11:00 ~ 10-14 11:00），不按自然日对齐；
        问「最近 24 小时」用它，问「今天 / 昨天」用 today / yesterday。
        limit：返回分组数上限（不传则 hour 24 / day 31 / week 12 / 其它维度 20；
        超过服务端上限会被夹紧）。它只决定返回多少行，**不改变查询时间范围**。
        结果超过体积上限时会继续少返回若干行（truncated=true），需要完整数据请缩小时间范围。
        sort：排序方向 desc=按所选指标降序取最高的 N 组（默认，问「什么最多」用它）、
        asc=按所选指标升序取最低的 N 组（问「什么最少」用它）；多指标时按主指标 metric 排；
        对 dimension=day 无效（时间维度固定最近 N 个 + 时间正序）。
        chart：**展示建议**（可选，bar=柱状图、line=折线图、pie=饼图），只随结果回给界面参考，
        不影响取数；问趋势优先 line、比大小优先 bar、看占比用 pie（占比类图在行数被截断时会失真）。
        过滤条件（都可选，可同时给，多个条件之间是「并且」的关系；留空表示不过滤）：
        agent_name / model_code / organization_name / provider_code / username 按对应名称
        **包含**匹配（organization_name 匹配当前组织名）；status=success 只看成功、
        failed 只看失败；call_type=chat 对话 / tool 工具模式 / embedding 向量化 / summary 摘要。

        返回摘要 + markdown 表格：数字必须逐字引用；未出现的分组表示该区间内无数据。
        数据范围由服务端按当前用户权限强制注入，无法通过参数绕过。
        """
        settings = get_settings()
        started_at = time.perf_counter()
        user_id = tool_ctx.user_id if tool_ctx else None
        agent_id = tool_ctx.agent_id if tool_ctx else None
        # 展示建议归一：正常路径已由 schema 校验成枚举，这里兼容直接调用原始协程时的裸字符串
        chart_type = ChartType(chart) if chart is not None else None
        base_detail: dict = {
            "metric": str(metric),
            "dimension": str(dimension),
            # 预设 code（如 last_7d）；与下面成功路径已解析区间的展示文案（timeRange）区分开，
            # 避免同名键互相覆盖导致预设值静默丢失
            "preset": str(time_range),
            "sort": str(sort),
            # 展示建议：未给时为 null（审计里显式记录「这次没给建议」）
            "chart": chart_type.value if chart_type is not None else None,
        }

        if not settings.analytics_enabled:
            await _record_analytics_audit(
                user_id=user_id,
                agent_id=agent_id,
                detail=base_detail,
                status=0,
                error_msg="analytics_disabled",
            )
            return ANALYTICS_DISABLED_TEXT, {}

        # 过滤条件在解析区间之前先归一：非法取值（超长 / 非白名单）走同一条「可读拒绝」路径
        applied = AppliedFilters(conditions=[], labels=[])
        resolved: list[MetricCode] = []
        window = None
        scope: UUID | None = None
        result = None
        try:
            # 指标列表先归一（去重 + 上限）：非法入参**在任何库操作之前**就拒绝
            resolved = resolve_metrics(metric, metrics)
            # 注意：这里的 status / call_type 是**过滤入参**，与下面审计调用的 status= 无关
            applied = build_filters(
                agent_name=agent_name,
                model_code=model_code,
                organization_name=organization_name,
                provider_code=provider_code,
                username=username,
                status=status,
                call_type=call_type,
            )
            window = resolve_time_range(time_range, start_date=start_date, end_date=end_date)
            # 短会话：流式阶段请求级会话已归还，工具不能依赖外部会话（与知识库检索工具一致）
            from app.core.database import AsyncSessionLocal

            # 整个取数段共用一个超时：resolve_scope 也会查库（超管判定 + 权限码），
            # 不能落在护栏之外 —— 否则库抖动时工具会无上限挂起，整条 SSE 流被卡住。
            async with asyncio.timeout(settings.analytics_timeout_s), AsyncSessionLocal() as db:
                scope = await analytics_query.resolve_scope(db, user_id)
                result = await analytics_query.run_group_query(
                    db,
                    metrics=resolved,
                    dimension=dimension,
                    window=window,
                    scope_user_id=scope,
                    limit=limit,
                    filters=applied,
                    sort=sort,
                )
        except AnalyticsError as exc:
            # 白名单外的取值 / 非法区间 / 非法过滤值：把可读原因回给模型，让它改用合法参数重试。
            # 过滤值自身非法时 `applied.labels` 仍为空 —— 审计不写未通过校验的输入。
            await _record_analytics_audit(
                user_id=user_id,
                agent_id=agent_id,
                detail={
                    **base_detail,
                    "metrics": [code.value for code in resolved],
                    "filters": applied.labels,
                    "reason": str(exc),
                },
                status=0,
                error_msg=str(exc),
            )
            return f"{exc}\n{catalog_text()}", {}

        # 结构化结果按**最终 JSON 的 UTF-8 字节数**收敛到 64 KiB：优先少返回几行，
        # 而不是让下游守卫整条丢掉 result（那样前端就拿不到任何数据）。
        fitted = analytics_query.fit_result(result, chart_type)
        if fitted is None:
            # 极小概率：连 1 行都放不下。必须显式降级并给出原因，不得静默丢结果。
            logger.warning(
                "业务数据结果超出字节预算且无法缩减 user_id={} agent_id={} rows={}",
                user_id,
                agent_id,
                len(result.rows),
            )
            await _record_analytics_audit(
                user_id=user_id,
                agent_id=agent_id,
                detail={
                    **base_detail,
                    "metrics": [code.value for code in result.metrics],
                    "filters": applied.labels,
                    "timeRange": window.label,
                    "rows": len(result.rows),
                    "degraded": "byte_budget",
                },
                status=1,
                error_msg="byte_budget_exceeded",
            )
            text = analytics_query.render_result(result)
            return (
                f"{text}\n\n查询结果体积过大，无法在单次返回限制内给出结构化结果。"
                "请缩小时间范围或降低 limit 后重新调用本工具。",
                {},
            )

        result, payload = fitted
        text = analytics_query.render_result(result)
        await _record_analytics_audit(
            user_id=user_id,
            agent_id=agent_id,
            detail={
                **base_detail,
                "metrics": [code.value for code in result.metrics],
                "filters": applied.labels,
                "timeRange": window.label,
                "start": window.start.isoformat(),
                "end": window.end.isoformat(),
                "rows": len(result.rows),
                "truncated": result.truncated,
                # 因 64 KiB 预算再缩减的行数（0 = 未触发）
                "trimmedByBudget": result.budget_trimmed,
                "limit": result.limit,
                "scope": "all" if scope is None else "self",
                "elapsedMs": round((time.perf_counter() - started_at) * 1000),
            },
            status=1,
        )
        return text, payload

    return business_data_query
