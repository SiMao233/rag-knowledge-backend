"""`business_data_query` 工具测试（不连 MySQL / 模型网关）。

守卫工具层的四条契约：
1. 模型可见参数只有业务参数（身份 / 数据范围**不进** schema，只能服务端注入）；
2. 能力关闭、无身份、区间非法都返回**可读文案**而不是异常（对话不被中断）；
3. 成功路径写审计（谁、什么范围、查了什么、多少行），审计失败不影响结果；
4. 中间件只在启用该工具时挂载，且限流只作用于本工具。

阶段 3 追加：成功路径的**结构化载荷**（`ToolMessage.artifact` → `steps[].result`）形状与守卫，
失败路径 artifact 必须为空 dict（视为「无结构化结果」）。
"""

import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

import app.core.database as database_module
from app.common.enums import AgentType, UsageCallType
from app.core.config import get_settings
from app.modules.agent.management.schema import AgentConfig
from app.modules.agent.management.service import _validate_tool_names
from app.modules.ai.analytics import query as analytics_query
from app.modules.ai.analytics import registry as registry_module
from app.modules.ai.analytics.query import GroupResult, GroupRow
from app.modules.ai.analytics.registry import (
    ChartType,
    DimensionCode,
    MetricCode,
    SortOrder,
    StatusFilter,
    TimeRangeCode,
    resolve_time_range,
)
from app.modules.ai.rag.grounding import has_non_kb_tools
from app.modules.ai.tooling.registry import BUSINESS_DATA_QUERY_TOOL
from app.modules.ai.tooling.runtime import (
    TOOL_ERROR_TEXT,
    ToolContext,
    _safe_tool_error,
    build_agent_middleware,
)
from app.modules.ai.tools import ANALYTICS_DISABLED_TEXT, build_tools
from app.modules.system.operation_log.service import OperationLogService

WINDOW = resolve_time_range(
    start_date="2026-10-08", end_date="2026-10-14", now=datetime(2026, 10, 14, 3, 0, tzinfo=UTC)
)


class _FakeResult:
    """`db.execute()` 的返回值替身：只实现 `.all()`。"""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeDatabase:
    """假会话工厂的可配置句柄：`rows` 决定 `execute().all()` 的返回。"""

    def __init__(self) -> None:
        self.rows: list[tuple[Any, ...]] = []
        self.sessions: list[Any] = []


@pytest.fixture
def analytics_settings():
    """覆盖 analytics_* 配置（get_settings 是 lru_cache 单例，用完必须还原）。"""
    settings = get_settings()
    keys = (
        "analytics_enabled",
        "analytics_timeout_s",
        "analytics_max_rows",
        "analytics_max_range_days",
        "analytics_max_tool_calls",
    )
    saved = {key: getattr(settings, key) for key in keys}
    yield settings
    for key, value in saved.items():
        setattr(settings, key, value)


@pytest.fixture
def fake_database(monkeypatch: pytest.MonkeyPatch) -> _FakeDatabase:
    """替换 `AsyncSessionLocal`（工具与审计都是**延迟导入**，故 patch 模块属性即可生效）。"""
    db = _FakeDatabase()

    class _FakeSession:
        def __init__(self) -> None:
            self.statements: list[Any] = []

        async def execute(self, stmt: Any) -> _FakeResult:
            self.statements.append(stmt)
            return _FakeResult(db.rows)

    class _FakeSessionFactory:
        async def __aenter__(self) -> Any:
            session = _FakeSession()
            db.sessions.append(session)
            return session

        async def __aexit__(self, *exc_info: Any) -> bool:
            return False

    monkeypatch.setattr(database_module, "AsyncSessionLocal", _FakeSessionFactory)
    return db


@pytest.fixture
def audit_records(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """捕获审计写入（绕过真实落库）。"""
    records: list[dict] = []

    async def _fake_record(self: Any, **kwargs: Any) -> None:
        records.append(kwargs)

    monkeypatch.setattr(OperationLogService, "record", _fake_record)
    return records


def _business_tool(tool_ctx: ToolContext | None = None):
    tools = build_tools({"tools": [BUSINESS_DATA_QUERY_TOOL]}, {"n": 0}, tool_ctx)
    return next(tool for tool in tools if tool.name == BUSINESS_DATA_QUERY_TOOL)


# ---- 工具契约 ----


def test_build_tools_two_arg_call_still_works() -> None:
    """向后兼容：老调用点（不传 tool_ctx）行为不变。"""
    tools = build_tools({"tools": ["knowledge_retrieval", "web_search"]}, {"n": 0})
    assert [tool.name for tool in tools] == ["knowledge_retrieval", "web_search"]


def test_tool_exposes_only_business_arguments() -> None:
    """身份 / 数据范围绝不进模型可见 schema（模型无法通过入参放大可见数据）。"""
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    assert set(tool.args) == {
        "metric",
        "dimension",
        "time_range",
        "start_date",
        "end_date",
        "limit",
        "sort",
        "metrics",
        "chart",
        "agent_name",
        "model_code",
        "organization_name",
        "provider_code",
        "username",
        "status",
        "call_type",
    }


def _enum_of(prop: dict) -> list[str]:
    """取参数枚举：可选枚举会被 JSON Schema 包一层 `anyOf`，这里统一剥出来。"""
    if "enum" in prop:
        return list(prop["enum"])
    return next(list(item["enum"]) for item in prop["anyOf"] if "enum" in item)


def test_metric_and_dimension_are_enumerated_in_wire_schema() -> None:
    """白名单取值必须出现在**发给模型**的参数枚举里（模型据此挑选，而不是靠猜）。"""
    from langchain_openai import ChatOpenAI

    tool = _business_tool()
    payload = ChatOpenAI(model="probe", api_key="not-set").bind_tools([tool]).kwargs["tools"]
    properties = payload[0]["function"]["parameters"]["properties"]

    assert properties["metric"]["enum"] == [code.value for code in MetricCode]
    assert properties["dimension"]["enum"] == [code.value for code in DimensionCode]
    assert properties["time_range"]["enum"] == [code.value for code in TimeRangeCode]
    assert _enum_of(properties["status"]) == [item.value for item in StatusFilter]
    assert _enum_of(properties["sort"]) == [item.value for item in SortOrder]
    assert _enum_of(properties["call_type"]) == [item.value for item in UsageCallType]
    assert _enum_of(properties["chart"]) == [item.value for item in ChartType]
    # 多指标是「指标枚举的数组」（可选）：剥掉 anyOf 后取 items.enum
    metrics_prop = next(item for item in properties["metrics"]["anyOf"] if item.get("type") == "array")
    assert metrics_prop["items"]["enum"] == [code.value for code in MetricCode]
    # 行数默认值改为「不传即按维度取默认」，故 schema 默认是 null 而不是 20
    assert properties["limit"]["default"] is None
    for name in ("agent_name", "model_code", "organization_name", "provider_code", "username"):
        assert "enum" not in json.dumps(properties[name])  # 名称类过滤是自由文本（包含匹配）


def test_new_tool_name_passes_write_side_validation() -> None:
    """写侧校验（创建 / 更新 Agent）必须接受新工具名（否则前端配不出来）。"""
    _validate_tool_names(AgentConfig(tools=[BUSINESS_DATA_QUERY_TOOL]))


def test_grounding_treats_business_tool_as_non_kb() -> None:
    """数据 Agent 配了业务工具 → 不因知识库 0 命中而拒答（既有设计，回归守卫）。"""
    assert has_non_kb_tools({"tools": [BUSINESS_DATA_QUERY_TOOL]}) is True
    assert has_non_kb_tools({"tools": ["knowledge_retrieval"]}) is False


def test_agent_type_defaults_include_business_query() -> None:
    config = AgentConfig(agent_type=AgentType.DATA_ANALYSIS)
    assert "business_query" in [code.value for code in config.capabilities]


# ---- 中间件 ----


def test_middleware_only_when_tool_enabled(analytics_settings) -> None:
    assert build_agent_middleware({"tools": ["knowledge_retrieval"]}) == []
    assert build_agent_middleware({}) == []

    middleware = build_agent_middleware({"tools": [BUSINESS_DATA_QUERY_TOOL]})
    assert [type(item).__name__ for item in middleware] == [
        "ToolCallLimitMiddleware",
        "ToolErrorMiddleware",
    ]
    limiter = middleware[0]
    assert limiter.tool_name == BUSINESS_DATA_QUERY_TOOL  # 只约束本工具
    assert limiter.run_limit == analytics_settings.analytics_max_tool_calls
    assert limiter.exit_behavior == "continue"


def test_tool_error_text_hides_original_exception() -> None:
    assert _safe_tool_error(TimeoutError("connect to db-1 timed out"), None) == TOOL_ERROR_TEXT
    assert _safe_tool_error(SQLAlchemyError("secret dsn"), None) == TOOL_ERROR_TEXT
    assert _safe_tool_error(ValueError("boom"), None) is None  # 其余异常保持原样上抛
    assert "db-1" not in TOOL_ERROR_TEXT


# ---- 执行路径 ----


async def test_disabled_returns_explicit_text(
    analytics_settings, fake_database, audit_records
) -> None:
    analytics_settings.analytics_enabled = False
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    text = await tool.ainvoke({"metric": "ai_calls", "dimension": "agent"})

    assert text == ANALYTICS_DISABLED_TEXT
    assert "未启用" in text
    # 关闭时不执行任何 SQL（会话可能因审计而创建，但不得有查询语句）
    assert all(not session.statements for session in fake_database.sessions)
    assert [record["status"] for record in audit_records] == [0]
    assert audit_records[0]["error_msg"] == "analytics_disabled"
    # 失败路径只有预设 code（成功路径才会补上已解析区间的展示文案）
    assert audit_records[0]["detail"]["preset"] == "last_7d"
    assert "timeRange" not in audit_records[0]["detail"]


async def test_missing_identity_returns_text(
    analytics_settings, fake_database, audit_records
) -> None:
    """无身份（Agent 测试运行）→ 拒绝执行并给出可读原因 + 可用取值。"""
    tool = _business_tool(None)

    text = await tool.ainvoke({"metric": "ai_calls", "dimension": "agent"})

    assert "无法识别当前用户" in text
    assert "可用指标" in text
    assert [record["status"] for record in audit_records] == [0]


async def test_invalid_range_returns_reason_with_catalog(
    analytics_settings, fake_database, audit_records
) -> None:
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    text = await tool.ainvoke(
        {"metric": "ai_calls", "dimension": "agent", "start_date": "2026-10-01"}
    )

    assert "必须同时提供" in text
    assert "可用指标" in text
    assert [record["status"] for record in audit_records] == [0]


async def test_happy_path_renders_table_and_writes_audit(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_id = uuid4()
    agent_id = uuid4()

    async def _global_scope(db: Any, scope_user: Any) -> Any:
        assert scope_user == user_id  # 身份来自闭包注入，而不是模型参数
        return None

    async def _fake_query(db: Any, **kwargs: Any) -> GroupResult:
        assert kwargs["metrics"] == [MetricCode.TOTAL_TOKENS]
        assert kwargs["dimension"] == DimensionCode.MODEL
        assert kwargs["scope_user_id"] is None  # 全局范围透传给查询
        return GroupResult(
            metric=MetricCode.TOTAL_TOKENS,
            dimension=DimensionCode.MODEL,
            window=WINDOW,
            rows=[GroupRow(name="deepseek-v4-flash", value=1234567)],
            limit=20,
        )

    monkeypatch.setattr(analytics_query, "resolve_scope", _global_scope)
    monkeypatch.setattr(analytics_query, "run_group_query", _fake_query)

    tool = _business_tool(ToolContext(user_id=user_id, agent_id=agent_id))
    text = await tool.ainvoke(
        {"metric": "total_tokens", "dimension": "model", "time_range": "last_7d"}
    )

    assert "数据查询结果" in text
    assert "| deepseek-v4-flash | 1,234,567 |" in text
    assert len(audit_records) == 1
    audit = audit_records[0]
    assert audit["status"] == 1
    assert audit["module"] == "ai"
    assert audit["action"] == "analyticsQuery"
    assert audit["detail"]["scope"] == "all"
    assert audit["detail"]["rows"] == 1
    assert audit["detail"]["metric"] == "total_tokens"
    assert audit["detail"]["agentId"] == agent_id.hex
    # 审计键名：预设 code 与已解析区间的展示文案分开（避免同名键互相覆盖）
    assert audit["detail"]["preset"] == "last_7d"
    assert "（Asia/Shanghai）" in audit["detail"]["timeRange"]


async def test_audit_failure_does_not_break_result(
    analytics_settings, fake_database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """审计属旁路能力：写不进去也必须正常返回查询结果。"""

    async def _boom(self: Any, **kwargs: Any) -> None:
        raise RuntimeError("audit table down")

    async def _global_scope(db: Any, scope_user: Any) -> Any:
        return None

    async def _fake_query(db: Any, **kwargs: Any) -> GroupResult:
        return GroupResult(
            metric=MetricCode.AI_CALLS,
            dimension=DimensionCode.AGENT,
            window=WINDOW,
            rows=[GroupRow(name="客服助手", value=7)],
            limit=20,
        )

    monkeypatch.setattr(OperationLogService, "record", _boom)
    monkeypatch.setattr(analytics_query, "resolve_scope", _global_scope)
    monkeypatch.setattr(analytics_query, "run_group_query", _fake_query)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text = await tool.ainvoke({"metric": "ai_calls", "dimension": "agent"})

    assert "| 客服助手 | 7 |" in text


async def test_full_composition_runs_real_query_and_render(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """工具 → **真实** `run_group_query` → 渲染 → 审计 的端到端组合。

    与上面的用例不同：这里只替换数据范围解析，查询与渲染都走真实实现，
    因此能抓到「工具传参与查询函数签名不一致」「数值格式化/排序语义错」这类问题。
    """
    # 假会话的行序与 SELECT 一致：[0]=分组展示名，[1]=聚合值
    fake_database.rows = [("deepseek-v4-flash", 1234567), ("qwen3-max", 4567)]

    async def _global_scope(db: Any, scope_user: Any) -> Any:
        return None

    monkeypatch.setattr(analytics_query, "resolve_scope", _global_scope)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text = await tool.ainvoke(
        {"metric": "total_tokens", "dimension": "model", "limit": 5}
    )

    assert "| deepseek-v4-flash | 1,234,567 |" in text
    assert "| qwen3-max | 4,567 |" in text
    assert "metric_total_tokens DESC" in str(fake_database.sessions[0].statements[0])
    assert len(audit_records) == 1
    assert audit_records[0]["status"] == 1
    assert audit_records[0]["detail"]["rows"] == 2
    assert audit_records[0]["detail"]["truncated"] is False
    assert audit_records[0]["detail"]["scope"] == "all"


# ---- 结构化载荷（阶段 3）：artifact → steps[].result ----


async def _raw_call(tool: Any, params: dict) -> tuple[str, dict]:
    """调用工具的**原始协程**，拿到 `(文本, artifact)`。

    为什么不用 `ainvoke`：`ainvoke` 只返回文本（content），artifact 只有经 ToolNode 执行时
    才挂到 `ToolMessage` 上；此处直接调原始协程即可检查载荷形状。
    """
    return await tool.coroutine(**params)


def _patch_global_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """把数据范围解析替换为「全局」，让查询与渲染走真实实现。"""

    async def _global_scope(db: Any, scope_user: Any) -> Any:
        return None

    monkeypatch.setattr(analytics_query, "resolve_scope", _global_scope)


async def test_success_payload_shape(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_database.rows = [("deepseek-v4-flash", 1234567)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    # 显式区间（而非 last_7d 预设）：断言与"当前时间"解耦，避免跨日抖动
    text, artifact = await _raw_call(
        tool,
        {
            "metric": "total_tokens",
            "dimension": "model",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
        },
    )

    assert set(artifact) == {
        "kind",
        "source",
        "metric",
        "dimension",
        "query",
        "columns",
        "rows",
        "rowCount",
        "truncated",
        "limit",
    }
    assert artifact["kind"] == "table"
    # 数据域标识（新数据域 = 新增一个 source 常量）
    assert artifact["source"] == "ai_usage"
    assert artifact["metric"] == {
        "code": "total_tokens",
        "label": "Token 总量",
        "unit": "token",
        "valueType": "int",
        "precision": 0,
    }
    assert artifact["dimension"] == {"code": "model", "label": "模型"}
    assert artifact["rows"] == [{"name": "deepseek-v4-flash", "value": 1234567}]
    assert artifact["rowCount"] == 1
    assert artifact["truncated"] is False
    # endDay 是**含当天**的展示日期（SQL 仍用左闭右开区间）
    assert artifact["query"]["timeRange"]["startDay"] == "2026-10-08"
    assert artifact["query"]["timeRange"]["endDay"] == "2026-10-14"
    # 取数条件与排序统一收在 query 下：filters 目前恒空；orderBy.field 与 columns[].key 同命名空间
    assert artifact["query"]["filters"] == []
    assert artifact["query"]["orderBy"] == {"field": "value", "direction": "desc"}
    assert "数据查询结果" in text  # 文本（进模型上下文）不变
    assert json.dumps(artifact, ensure_ascii=False)  # 载荷必须可 JSON 序列化


async def test_day_dimension_orders_by_time_ascending(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """时间维度按时间正序（`name`/`asc`），其余维度按所选指标降序（`value`/`desc`）。"""
    fake_database.rows = [("2026-10-14", 30), ("2026-10-13", 20)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(
        tool,
        {
            "metric": "ai_calls",
            "dimension": "day",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
        },
    )

    assert artifact["query"]["orderBy"] == {"field": "name", "direction": "asc"}
    assert artifact["source"] == "ai_usage"
    assert artifact["query"]["filters"] == []


async def test_money_payload_keeps_precision_as_string(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """金额以字符串保留 `Numeric(18,6)` 原始精度（Decimal 不能进 SSE / 落库出口）。"""
    fake_database.rows = [("deepseek-v4-flash", Decimal("12.345600"))]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(tool, {"metric": "total_cost", "dimension": "model"})

    assert artifact["rows"] == [{"name": "deepseek-v4-flash", "value": "12.345600"}]
    assert artifact["metric"]["valueType"] == "decimal"
    assert artifact["metric"]["precision"] == 2
    assert artifact["metric"]["unit"] == "元"
    json.dumps(artifact, ensure_ascii=False)  # 不得含 Decimal / date 对象


async def test_empty_result_still_returns_payload(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_database.rows = []
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(tool, {"metric": "ai_calls", "dimension": "agent"})

    assert artifact["kind"] == "table"
    assert artifact["rows"] == []
    assert artifact["rowCount"] == 0


async def test_disabled_returns_empty_artifact(
    analytics_settings, fake_database, audit_records
) -> None:
    analytics_settings.analytics_enabled = False
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    text, artifact = await _raw_call(tool, {"metric": "ai_calls", "dimension": "agent"})

    assert text == ANALYTICS_DISABLED_TEXT
    assert artifact == {}


async def test_missing_identity_returns_empty_artifact(
    analytics_settings, fake_database, audit_records
) -> None:
    tool = _business_tool(None)

    text, artifact = await _raw_call(tool, {"metric": "ai_calls", "dimension": "agent"})

    assert "无法识别当前用户" in text
    assert artifact == {}


async def test_invalid_range_returns_empty_artifact(
    analytics_settings, fake_database, audit_records
) -> None:
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    text, artifact = await _raw_call(
        tool, {"metric": "ai_calls", "dimension": "agent", "start_date": "2026-10-01"}
    )

    assert "必须同时提供" in text
    assert artifact == {}


async def test_scope_resolution_is_inside_the_timeout_guard(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归守卫：数据范围解析（权限查库）也必须在 `analytics_timeout_s` 之内。

    历史问题：超时只包住了聚合查询，`resolve_scope` 的两条权限查询在护栏之外 ——
    库抖动时工具会无上限挂起并卡住整条 SSE 流。此处让 `resolve_scope` 挂起，
    断言超时确实生效（抛出的 `TimeoutError` 由 `ToolErrorMiddleware` 转成固定文案）。
    """
    analytics_settings.analytics_timeout_s = 0.01

    async def _slow_scope(db: Any, user_id: Any) -> Any:
        await asyncio.sleep(0.5)
        return None

    monkeypatch.setattr(analytics_query, "resolve_scope", _slow_scope)
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    with pytest.raises(TimeoutError):
        await tool.ainvoke({"metric": "ai_calls", "dimension": "agent"})


# ---- 过滤 / 排序（阶段 4）----


async def test_payload_and_audit_carry_filters_and_sort(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """过滤条件进载荷（仅展示文案）与审计；排序方向进 `orderBy` 与审计。"""
    fake_database.rows = [("qwen3-max", 4567)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text, artifact = await _raw_call(
        tool,
        {
            "metric": "total_tokens",
            "dimension": "model",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
            "sort": "asc",
            "model_code": "qwen",
            "status": "failed",
        },
    )

    assert artifact["query"]["filters"] == [
        {"label": "模型 包含「qwen」"},
        {"label": "状态 = 失败"},
    ]
    assert artifact["query"]["orderBy"] == {"field": "value", "direction": "asc"}
    assert "- 过滤：模型 包含「qwen」、状态 = 失败" in text
    assert "- 排序：按Token 总量升序" in text
    # 过滤列与排序方向确实进了语句（不是只改了展示）
    sql = str(fake_database.sessions[0].statements[0])
    assert "ai_usage_record.model_code LIKE" in sql
    assert "metric_total_tokens ASC" in sql
    assert audit_records[0]["detail"]["filters"] == ["模型 包含「qwen」", "状态 = 失败"]
    assert audit_records[0]["detail"]["sort"] == "asc"


async def test_day_dimension_sort_request_is_reflected_as_fixed_ascending(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """时间维度忽略 `sort`：载荷仍报 `name`/`asc`，语句仍是「按时间倒序取最近 N 个」。"""
    fake_database.rows = [("2026-10-14", 30), ("2026-10-13", 20)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(
        tool,
        {
            "metric": "ai_calls",
            "dimension": "day",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
            "sort": "asc",
        },
    )

    assert artifact["query"]["orderBy"] == {"field": "name", "direction": "asc"}
    assert [row["name"] for row in artifact["rows"]] == ["2026-10-13", "2026-10-14"]
    assert "ai_usage_record.usage_date DESC" in str(fake_database.sessions[0].statements[0])


async def test_invalid_filter_value_returns_reason_without_touching_db(
    analytics_settings, fake_database, audit_records
) -> None:
    """非白名单过滤取值走可读拒绝：不查库、artifact 为空、审计记失败且不写非法输入。"""
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    text, artifact = await _raw_call(
        tool, {"metric": "ai_calls", "dimension": "agent", "status": "失败"}
    )

    assert "取值不支持" in text
    assert "success、failed" in text  # 拒绝原因里要给出可用取值，模型据此重试
    assert "可用指标" in text
    assert artifact == {}
    # 未通过校验就不执行任何 SQL（审计会话是旁路，只记账不查业务表）
    assert [session.statements for session in fake_database.sessions] == [[]]
    assert [record["status"] for record in audit_records] == [0]
    assert audit_records[0]["detail"]["filters"] == []


async def test_empty_result_with_filters_tells_model_to_widen(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_database.rows = []
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text, artifact = await _raw_call(
        tool, {"metric": "ai_calls", "dimension": "agent", "agent_name": "不存在的 Agent"}
    )

    assert "没有任何记录" in text
    assert "过滤条件可能过窄" in text
    assert artifact["rows"] == []
    assert artifact["rowCount"] == 0
    assert artifact["query"]["filters"] == [{"label": "Agent 包含「不存在的 Agent」"}]


async def test_regular_user_scope_survives_filters_and_new_dimension(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """组合守卫：普通用户的数据范围 + `username` 过滤 + `provider` 分组必须同时生效。"""
    user_id = uuid4()
    fake_database.rows = [("openai", 10)]

    async def _self_scope(db: Any, scope_user: Any) -> Any:
        assert scope_user == user_id
        return user_id  # 非超管：只能看自己

    monkeypatch.setattr(analytics_query, "resolve_scope", _self_scope)

    tool = _business_tool(ToolContext(user_id=user_id, agent_id=uuid4()))
    _text, artifact = await _raw_call(
        tool,
        {"metric": "total_tokens", "dimension": "provider", "username": "张三"},
    )

    sql = str(fake_database.sessions[0].statements[0])
    assert "ai_usage_record.user_id =" in sql  # 数据范围仍强制生效
    assert "ai_usage_record.username LIKE" in sql  # 过滤叠加
    assert "ai_usage_record.provider_id" in sql  # 新维度的分组键
    assert "ai_usage_record.provider_code" in sql  # 新维度的展示名
    assert artifact["dimension"] == {"code": "provider", "label": "模型供应商"}
    assert audit_records[0]["detail"]["scope"] == "self"
    assert audit_records[0]["detail"]["filters"] == ["用户 包含「张三」"]


# ---- 多指标与图形建议（阶段 5）----


async def test_multi_metric_end_to_end_renders_wide_table_and_series_payload(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多指标：一句 SQL 出多列 → 文本宽表 + `series` 载荷 + 审计记录全部指标与图型建议。"""
    # 行序与 SELECT 一致：[0]=分类轴名称，[1..]=各指标值（与 metrics 顺序相同）
    fake_database.rows = [("2026-10-14", 300, "12.345600")]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text, artifact = await _raw_call(
        tool,
        {
            "metric": "total_tokens",
            "metrics": ["total_cost"],
            "dimension": "day",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
            "chart": "line",
        },
    )

    assert "| 日期 | Token 总量（token） | 调用成本（元） |" in text
    assert "| 2026-10-14 | 300 | 12.35 |" in text
    assert set(artifact) == {
        "kind",
        "source",
        "metric",
        "dimension",
        "query",
        "columns",
        "rows",
        "rowCount",
        "truncated",
        "limit",
        "chart",
    }
    assert artifact["kind"] == "series"
    assert artifact["dimension"] == {"code": "day", "label": "日期", "dataType": "date"}
    assert artifact["metric"]["code"] == "total_tokens"  # 主指标
    assert [column["key"] for column in artifact["columns"]] == ["total_tokens", "total_cost"]
    assert artifact["rows"] == [
        {"name": "2026-10-14", "values": {"total_tokens": 300, "total_cost": "12.345600"}}
    ]
    assert artifact["query"]["orderBy"] == {"field": "name", "direction": "asc"}
    assert artifact["chart"] == {"type": "line"}
    assert audit_records[0]["status"] == 1
    assert audit_records[0]["detail"]["metrics"] == ["total_tokens", "total_cost"]
    assert audit_records[0]["detail"]["metric"] == "total_tokens"
    assert audit_records[0]["detail"]["chart"] == "line"


async def test_single_metric_payload_has_no_chart_key(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模型没给建议时：单指标载荷既没有 `chart` 键，也没有多余的形状变化。"""
    fake_database.rows = [("deepseek-v4-flash", 1234567)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(
        tool,
        {
            "metric": "total_tokens",
            "dimension": "model",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
        },
    )

    assert artifact["kind"] == "table"
    assert "chart" not in artifact
    assert artifact["query"]["orderBy"] == {"field": "value", "direction": "desc"}
    assert audit_records[0]["detail"]["chart"] is None
    assert audit_records[0]["detail"]["metrics"] == ["total_tokens"]


async def test_extra_metrics_over_cap_is_rejected_before_touching_db(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """额外指标超上限：可读拒绝 + 不执行任何 SQL（校验发生在开库之前）。"""
    # 现有目录只有 5 个非主指标，够不到上限，故把上限调小来触发真实分支
    monkeypatch.setattr(analytics_settings, "analytics_max_rows", 50)
    monkeypatch.setattr(registry_module, "MAX_EXTRA_METRICS", 1)
    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))

    text, artifact = await _raw_call(
        tool,
        {
            "metric": "ai_calls",
            "metrics": ["total_tokens", "total_cost"],
            "dimension": "model",
        },
    )

    assert "额外指标最多 1 个" in text
    assert "当前 2 个" in text
    assert "可用指标" in text  # 拒绝原因附带可用取值，模型可改参数重试
    assert artifact == {}
    assert [session.statements for session in fake_database.sessions] == [[]]  # 只开了审计会话
    assert [record["status"] for record in audit_records] == [0]


async def test_duplicate_metrics_are_deduped_and_day_payload_uses_partial_limit(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """重复指标只算一次；时间维度不传 limit 时默认 31（覆盖整月趋势）。"""
    fake_database.rows = [("2026-10-14", 300)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(
        tool,
        {
            "metric": "total_tokens",
            "metrics": ["total_tokens", "total_tokens"],
            "dimension": "day",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
        },
    )

    # 去重后只剩主指标 → 仍是单指标路径（table），不会因为传了 metrics 就变成 series
    assert artifact["kind"] == "table"
    assert artifact["limit"] == 31
    assert audit_records[0]["detail"]["metrics"] == ["total_tokens"]


def test_invalid_chart_value_fails_schema_validation() -> None:
    """图型取值非法时走**既有参数校验机制**（Pydantic），既不静默降级也不影响别的参数。"""
    from pydantic import ValidationError

    tool = _business_tool()
    schema = tool.args_schema

    payload = {"metric": "ai_calls", "dimension": "agent", "chart": "scatter"}
    with pytest.raises(ValidationError) as exc:
        schema.model_validate(payload)
    assert "chart" in str(exc.value)

    # 合法取值（含省略）都能通过，且不会把其它参数一起判错
    assert schema.model_validate({"metric": "ai_calls", "dimension": "agent"}).chart is None
    assert schema.model_validate(payload | {"chart": "pie"}).chart is ChartType.PIE


# ---- 小时粒度、空值与字节预算（阶段 6）----


async def test_hour_dimension_default_limit_is_24(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hour 不传 limit 时默认 24 行；查询窗口仍由时间预设决定（此处 7 天）。"""
    fake_database.rows = [("2026-10-14 13:00", 5)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    _text, artifact = await _raw_call(
        tool,
        {
            "metric": "ai_calls",
            "dimension": "hour",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
        },
    )

    assert artifact["limit"] == 24
    assert artifact["rows"][0]["name"] == "2026-10-14 13:00"
    stmt = fake_database.sessions[0].statements[0]
    assert stmt._limit == 25  # limit + 1 判截断
    # 时间窗口没有被默认行数缩成一天：WHERE 仍覆盖 7 个自然日
    bounds = sorted(v for v in stmt.compile().params.values() if isinstance(v, datetime))
    assert (bounds[1] - bounds[0]).days == 7


async def test_avg_latency_null_value_end_to_end(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """平均延迟为 NULL 时：载荷是 `null`、文本是 `-`，不得写成 0。"""
    fake_database.rows = [("deepseek-v4-flash", None)]
    _patch_global_scope(monkeypatch)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text, artifact = await _raw_call(
        tool,
        {
            "metric": "avg_latency_ms",
            "dimension": "model",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
        },
    )

    assert artifact["rows"] == [{"name": "deepseek-v4-flash", "value": None}]
    assert "| deepseek-v4-flash | - |" in text


async def test_byte_budget_trims_rows_and_syncs_metadata(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超 64 KiB（此处调小预算以便构造）：少返回几行，元数据与摘要同步，artifact 仍能通过守卫。"""
    from app.modules.ai.chat.messages import split_tool_artifact

    names = [f"{index:02d}-" + "很长的中文分组名称" * 4 for index in range(12)]
    fake_database.rows = [(name, 7, "1.234567") for name in names]
    _patch_global_scope(monkeypatch)
    monkeypatch.setattr(analytics_query, "RESULT_MAX_BYTES", 1800)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text, artifact = await _raw_call(
        tool,
        {
            "metric": "ai_calls",
            "metrics": ["total_cost"],
            "dimension": "agent",
            "start_date": "2026-10-08",
            "end_date": "2026-10-14",
            "limit": 12,
        },
    )

    kept = len(artifact["rows"])
    assert 0 < kept < 12
    assert artifact["rowCount"] == artifact["limit"] == kept
    assert artifact["truncated"] is True
    assert artifact["kind"] == "series"
    # 保留排名靠前的行（原顺序前 kept 个）
    assert [row["name"] for row in artifact["rows"]] == names[:kept]
    assert "结果体积超过上限" in text
    assert len(json.dumps(artifact, ensure_ascii=False).encode("utf-8")) <= 1800
    # 工具产出的载荷必须能通过下游守卫（否则前端拿不到数据）
    assert split_tool_artifact(artifact) == (None, artifact)
    assert audit_records[0]["detail"]["trimmedByBudget"] == 12 - kept
    assert audit_records[0]["detail"]["rows"] == kept


async def test_byte_budget_degradation_is_explicit_not_silent(
    analytics_settings, fake_database, audit_records, monkeypatch: pytest.MonkeyPatch
) -> None:
    """连 1 行都放不下：显式降级（空 artifact + 可读原因 + 审计标记），不静默返回「完整」结果。"""
    fake_database.rows = [("deepseek", 7), ("qwen", 3)]
    _patch_global_scope(monkeypatch)
    monkeypatch.setattr(analytics_query, "RESULT_MAX_BYTES", 1)

    tool = _business_tool(ToolContext(user_id=uuid4(), agent_id=uuid4()))
    text, artifact = await _raw_call(
        tool, {"metric": "ai_calls", "dimension": "model", "limit": 2}
    )

    assert artifact == {}
    assert "体积过大" in text
    assert "缩小时间范围或降低 limit" in text
    assert audit_records[0]["status"] == 1  # 查询本身成功，只是结构化结果降级
    assert audit_records[0]["detail"]["degraded"] == "byte_budget"
    assert audit_records[0]["error_msg"] == "byte_budget_exceeded"
