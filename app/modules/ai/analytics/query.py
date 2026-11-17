"""受控查询构造器与结果渲染（「模型不能写 SQL」的执行保证）。

本模块只做三件事，全部围绕白名单：
- **构造**：按 `registry` 里的指标 / 维度拼 `Select`（`where create_time ∈ [start, end)` +
  数据范围 + `group_by` + `order_by` + `limit`），绝不接受调用方传入的 SQL 片段或列名；
- **执行**：行数上限夹紧到 `analytics_max_rows`，多取一行用于判定「是否被截断」；
  超时由 `analytics_timeout_s` 强制（`asyncio.timeout`），超时抛 `TimeoutError`，
  由工具的异常中间件统一转成可读文案（不把库异常细节暴露给模型）；
- **渲染**：摘要 + markdown 表格 + 截断 / 空结果说明 + 「数字必须逐字引用」的硬约束；
- **收敛**：`fit_result` 按最终 JSON 的 UTF-8 字节数缩减行数，保证结构化结果不超过
  `RESULT_MAX_BYTES`（64 KiB）；缩减后 `rowCount` / `limit` / `truncated` 与摘要同步。

数据范围（与 `UsageService._scope_user_id` 同源语义）：超级管理员或持有 `usage:stat:all`
者可查全局；否则强制只看本人数据。**取不到用户身份时不放行**（宁可不答，不可越权）。

排序语义（刻意区分两类维度）：
- 时间维度 `hour` / `day` / `week`：按时间倒序取最近 N 个有数据的桶，返回时反转为时间正序
  （**先选后转**：不是「对全部日期正序再截断」，否则会变成最早的 N 天）；`sort` 对它无效。
- 其它维度：按所选指标升 / 降序，`desc` 取「该指标最高的 N 组」（Top-N），
  `asc` 取「最低的 N 组」（Bottom-N）—— 排序方向决定的是**取哪 N 组**，不只是展示顺序。

过滤语义：过滤条件只作为额外 `WHERE`（一律 AND），与时间区间、数据范围三者叠加；
条件与文案都由 `registry.build_filters` 同源产出，本模块不接受调用方传入的 SQL 片段或列名。
"""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.modules.ai.analytics.registry import (
    DATA_SOURCE,
    AnalyticsError,
    AppliedFilters,
    ChartType,
    DimensionCode,
    MetricCode,
    MetricSpec,
    SortOrder,
    TimeWindow,
    dimension_spec,
    metric_spec,
)
from app.modules.ai.steps import RESULT_MAX_BYTES, ResultKind
from app.modules.system.organization.model import Organization
from app.modules.usage.model import AiUsageRecord

# 模型未指定 limit 时的默认分组数
DEFAULT_LIMIT = 20
# 时间维度的默认行数：**只决定未显式指定 limit 时的返回规模**，不限制查询时间范围
# （时间范围仍由预设计算；长区间由 limit / 字节预算截断并标记 truncated）。
# - hour 24：一整天的小时桶（更长区间请显式传 limit，上限 ANALYTICS_MAX_ROWS）
# - day 31：覆盖「近 30 天 / 自然月」
# - week 12：约一个季度
DEFAULT_LIMITS: dict[DimensionCode, int] = {
    DimensionCode.HOUR: 24,
    DimensionCode.DAY: 31,
    DimensionCode.WEEK: 12,
}
# 分组名展示上限（agent_name 最长 255，直接拼表会把上下文塞满）
NAME_LIMIT = 40
# 返回给模型的文本总长上限（表格过长时从尾部裁剪并标注）
RESULT_TEXT_LIMIT = 4000

# 渲染文案里对模型的硬约束：数字只能来自本次返回
CITATION_RULE = (
    "请逐字引用上表数字（不要估算、换算或补充表外数据）。"
    "需要其它指标 / 维度 / 时间范围时请重新调用本工具。"
)


@dataclass
class GroupRow:
    """一个分组的查询结果（只保留展示所需的名称与数值）。

    `value`：**主指标**的值（既有渲染 / 载荷 / 断言继续用它）；
    `values`：指标码 → 值（**含主指标**，单指标查询也填），多指标渲染与 `series` 载荷读它。
    """

    name: str
    value: Any
    values: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupResult:
    """一次分组查询的结果（已按展示顺序排好，且已按上限裁剪）。"""

    # 主指标（排序依据）；既有调用点继续用 `metric`，多指标的其余指标在 `extra_metrics`
    metric: MetricCode
    dimension: DimensionCode
    window: TimeWindow
    rows: list[GroupRow] = field(default_factory=list)
    limit: int = DEFAULT_LIMIT
    truncated: bool = False
    # 已应用过滤条件的展示文案（与条件同序同源；无过滤时为 []）
    filters: list[str] = field(default_factory=list)
    # **生效**的排序方向：时间维度恒为 `asc`（展示顺序），其余沿用入参
    sort: SortOrder = SortOrder.DESC
    # 主指标之后的额外指标（去重、按首次出现顺序；单指标查询为空列表）
    extra_metrics: list[MetricCode] = field(default_factory=list)
    # 因 64 KiB 字节预算再缩减掉的行数（0 = 未触发；**不写进载荷**，只用于摘要与测试）
    budget_trimmed: int = 0

    @property
    def metrics(self) -> list[MetricCode]:
        """本次查询的全部指标（**主指标在前**，无重复）。"""
        return [self.metric, *self.extra_metrics]


def default_limit(dimension: DimensionCode | str) -> int:
    """按维度给默认行数：hour 24 / day 31 / week 12，其余维度 20。

    默认值只影响「没传 limit 时返回多少行」，**不影响查询时间范围**（范围由时间预设决定）；
    时间维度仍是「按桶倒序取最近 N 个 → 展示时正序」。
    """
    return DEFAULT_LIMITS.get(dimension_spec(dimension).code, DEFAULT_LIMIT)

def clamp_limit(limit: int | None, *, dimension: DimensionCode | str | None = None) -> int:
    """把请求的分组数夹紧到 `[1, analytics_max_rows]`（超限夹紧，不报错）。

    `limit` 为 `None`（模型没传）时按维度取默认值（见 `default_limit`）；
    显式传值的行为与改造前一致（含非法值回落到默认、`0` / 负数夹到 1）。
    """
    upper = max(1, int(get_settings().analytics_max_rows))
    fallback = min(default_limit(dimension) if dimension is not None else DEFAULT_LIMIT, upper)
    if limit is None:
        return fallback
    try:
        value = int(limit)
    except (TypeError, ValueError):
        return fallback
    return max(1, min(value, upper))


def build_group_query(
    *,
    metrics: Sequence[MetricCode | str],
    dimension: DimensionCode | str,
    start: datetime,
    end: datetime,
    scope_user_id: UUID | None,
    limit: int,
    filters: AppliedFilters | None = None,
    sort: SortOrder | str = SortOrder.DESC,
) -> Select:
    """按白名单拼一条分组聚合语句（多取一行用于判定截断）。

    `metrics` 非空且**主指标在前**（调用方用 `registry.resolve_metrics` 归一）：每个指标产出一列
    `metric_<指标码>`；排序用**主指标**（`metrics[0]`），多指标时不按合计排。
    单指标时生成的语句与改造前逐字一致（由 `tests/test_analytics_query.py` 的冻结断言守卫）。
    """
    metric_specs = _metric_specs_of(metrics)
    dimension_meta = dimension_spec(dimension)
    key = dimension_meta.key()
    name = dimension_meta.name()
    # 别名按指标命名（metric_total_tokens 等）：SQL 自解释，也便于断言「排序用的是主指标」。
    # 聚合表达式一律取自注册表（受控定义），模型输入只用于**选**指标，不会拼进 SQL 片段。
    values = [
        spec.expression().label(f"metric_{spec.code.value}") for spec in metric_specs
    ]

    # 只 SELECT 展示要用的列（分类轴名称 + 每个指标一列）：分组键只参与 GROUP BY / ORDER BY。
    # `select_from` 显式钉住左表：组织维度的展示名来自 sys_organization，若靠列推断 FROM，
    # 下面的 outerjoin 会因「多个 FROM 都可连接」而报二义错误。
    stmt: Select = (
        select(name.label("group_name"), *values)
        .select_from(AiUsageRecord)
        .where(AiUsageRecord.create_time >= start, AiUsageRecord.create_time < end)
    )
    if dimension_meta.join_organization:
        stmt = stmt.outerjoin(Organization, Organization.id == AiUsageRecord.organization_id)
    if scope_user_id is not None:
        stmt = stmt.where(AiUsageRecord.user_id == scope_user_id)
    # 过滤条件：与时间区间、数据范围是 AND 关系（只缩小可见数据，不改变数据范围语义）
    for condition in filters.conditions if filters else ():
        stmt = stmt.where(condition)

    if dimension_meta.chronological:
        # 时间维度固定「按时间倒序取最近 N 个」（展示时再反转成正序）：
        # 这里若跟随 `sort` 就会变成「最早的 N 天」，与「最近 N 天」语义相反。
        order = key.desc()
    else:
        # 排序方向决定取 Top-N 还是 Bottom-N（不只是展示顺序）；多指标按**主指标**排
        order = values[0].desc() if SortOrder(sort) is SortOrder.DESC else values[0].asc()
    return stmt.group_by(key, name).order_by(order).limit(limit + 1)


def _metric_specs_of(metrics: Sequence[MetricCode | str]) -> list[MetricSpec]:
    """把指标码列表转成元数据列表（非白名单取值抛可读原因；空列表属调用方错误）。"""
    specs = [metric_spec(item) for item in metrics]
    if not specs:
        raise AnalyticsError("至少需要一个指标")
    return specs


async def run_group_query(
    db: AsyncSession,
    *,
    metrics: Sequence[MetricCode | str],
    dimension: DimensionCode | str,
    window: TimeWindow,
    scope_user_id: UUID | None,
    limit: int | None = None,
    filters: AppliedFilters | None = None,
    sort: SortOrder | str = SortOrder.DESC,
) -> GroupResult:
    """执行分组查询：夹紧上限 → 强制超时 → 判定截断 → 按展示顺序返回。"""
    metric_specs = _metric_specs_of(metrics)
    dimension_meta = dimension_spec(dimension)
    effective = clamp_limit(limit, dimension=dimension_meta.code)
    stmt = build_group_query(
        metrics=metrics,
        dimension=dimension,
        start=window.start,
        end=window.end,
        scope_user_id=scope_user_id,
        limit=effective,
        filters=filters,
        sort=sort,
    )
    timeout_s = float(get_settings().analytics_timeout_s)
    async with asyncio.timeout(timeout_s):
        raw_rows = (await db.execute(stmt)).all()

    truncated = len(raw_rows) > effective
    # 行序：[0]=group_name（分组展示名），[1..]=各指标的聚合值（顺序与 `metric_specs` 一致）
    codes = [spec.code for spec in metric_specs]
    rows: list[GroupRow] = []
    for raw in raw_rows[:effective]:
        values = {
            spec.code.value: _result_value(spec, raw[index + 1])
            for index, spec in enumerate(metric_specs)
        }
        rows.append(
            GroupRow(name=_display_name(raw[0]), value=values[codes[0].value], values=values)
        )
    # 时间维度取的是「最近 N 个」，展示时反转为时间正序（便于读趋势）
    if dimension_meta.chronological:
        rows.reverse()
    return GroupResult(
        metric=codes[0],
        dimension=dimension_meta.code,
        window=window,
        rows=rows,
        limit=effective,
        truncated=truncated,
        filters=list(filters.labels) if filters else [],
        sort=SortOrder.ASC if dimension_meta.chronological else SortOrder(sort),
        extra_metrics=codes[1:],
    )


async def resolve_scope(db: AsyncSession, user_id: UUID | None) -> UUID | None:
    """解析数据范围：返回 `None` 表示可查全局，否则只能查该用户。

    与 `UsageService._scope_user_id` 同源语义（超管 / `usage:stat:all` → 全局）。
    取不到用户身份时抛 `AnalyticsError`：测试运行（`AgentService.run`）等无身份场景
    宁可拒绝，也不放宽到全局。
    """
    if user_id is None:
        raise AnalyticsError("无法识别当前用户，无法执行数据查询")
    # 延迟导入：与 usage 模块同样考虑（避免模块级导入环）
    from app.modules.system.permission.repository import PermissionRepository
    from app.modules.usage.codes import PermissionCode as UsagePermissionCode

    repo = PermissionRepository(db)
    if await repo.is_superuser(user_id):
        return None
    codes = await repo.get_user_permission_codes(user_id)
    if UsagePermissionCode.USAGE_STAT_ALL in codes:
        return None
    return user_id


def format_value(metric: MetricSpec, value: Any) -> str:
    """按指标单位格式化数值（千分位；金额保留小数位）。"""
    if value is None:
        return "-"
    try:
        if metric.precision == 0:
            return f"{int(value):,}"
        return f"{Decimal(str(value)):,.{metric.precision}f}"
    except (TypeError, ValueError, ArithmeticError):
        return str(value)


def build_result_payload(result: GroupResult, chart: ChartType | None = None) -> dict:
    """构造给前端的结构化载荷（`ToolMessage.artifact` → `steps[].result`）。

    按指标数量分派形状：**单指标 → `kind=table`（与阶段 4 逐字一致）**；多指标 → `kind=series`。
    `chart` 是模型给的**展示建议**（只做枚举白名单校验），给了才写进载荷，**不给则不带该键**。

    约定（**冻结语义**，前端按此渲染）：
    - 键名一律 camelCase，且落库、SSE 事件、历史读回三处是**同一份**（不做大小写转换）；
    - **字段划分原则**：`query` = 本次查询的**取数条件与排序**；顶层 = **结果本身的形状与元数据**；
    - 只放 JSON 原生类型：计数 / Token 为 int；**金额为字符串**（保留 `Numeric(18,6)` 原始精度，
      与 usage 出参把 Decimal 序列化为字符串的既有约定一致）；日期为 `YYYY-MM-DD` 字符串；
    - `source`：数据域标识（当前恒为 `ai_usage`）；**新数据域 = 新增一个 source 常量**；
    - `query.filters`：已应用的过滤条件，按生效顺序排列；元素是**仅含展示文案**的对象
      （如 `{"label": "Agent 包含「客服」"}`），不含字段名 / 原始值；无过滤时为 `[]`；
    - `query.timeRange`：**无时间条件的查询不输出该键**（键缺省 ≠ 无数据）；今天恒存在。
      `endDay` 是**含当天**的展示日期，SQL 仍用左闭右开 `[start, end)`；
    - `query.orderBy.field` 与 `rows` 的键（= `columns[].key`）**同命名空间**：
      时间维度固定按时间正序（`name`/`asc`）；单指标按 `value`、多指标按**主指标码**，
      方向由工具的 `sort` 决定；
    - `metric` / `dimension`：**仅 `kind=table` 有意义**的可选字段（`metric` = 主指标）；
    - `dimension.dataType`（`date` / `category`）**仅多指标（`series`）下发**，单指标载荷逐字不变；
    - `kind` 表达**数据结构而非渲染方式**：`kind=table` = 分类轴（`rows[].name`）+ 单个数值
      （`rows[].value`）；`kind=series` = 分类轴 + **每个指标一个系列**（`columns[].key` 即指标码，
      `rows[].values` 是「指标码 → 数值」的映射，**不得按数组位置关联指标**）；
    - `rowCount` = **实际返回行数**（不含为判定截断而多取的那一行）；`truncated` 表示是否因行数上限省略了数据；
    - 成功但无数据时仍返回本载荷（`rows: []`、`rowCount: 0`），便于前端统一渲染「该区间无数据」。
    """
    metric_specs = _metric_specs_of(result.metrics)
    metric = metric_specs[0]
    dimension = dimension_spec(result.dimension)
    multi = len(metric_specs) > 1
    payload: dict = {
        "kind": ResultKind.SERIES.value if multi else ResultKind.TABLE.value,
        "source": DATA_SOURCE,
        "metric": _metric_payload(metric),
        "dimension": {
            "code": dimension.code.value,
            "label": dimension.label,
            **({"dataType": dimension.data_type.value} if multi else {}),
        },
        "query": {
            "timeRange": {
                "label": result.window.label,
                "startDay": result.window.start_day.isoformat(),
                "endDay": result.window.end_day.isoformat(),
            },
            "filters": [{"label": label} for label in result.filters],
            "orderBy": (
                {"field": "name", "direction": SortOrder.ASC.value}
                if dimension.chronological
                else {
                    "field": "value" if not multi else metric.code.value,
                    "direction": result.sort.value,
                }
            ),
        },
        "columns": (
            _table_columns(dimension.label, metric)
            if not multi
            else [
                {
                    "key": spec.code.value,
                    "label": f"{spec.label}（{spec.unit}）",
                    "unit": spec.unit,
                    "valueType": _value_type(spec),
                    "precision": spec.precision,
                }
                for spec in metric_specs
            ]
        ),
        "rows": (
            [{"name": row.name, "value": _result_value(metric, row.value)} for row in result.rows]
            if not multi
            else [
                {
                    "name": row.name,
                    "values": {
                        spec.code.value: _result_value(
                            spec, _raw_value(row, spec.code, multi=True)
                        )
                        for spec in metric_specs
                    },
                }
                for row in result.rows
            ]
        ),
        "rowCount": len(result.rows),
        "truncated": result.truncated,
        "limit": result.limit,
    }
    if chart is not None:
        # 展示建议：给了才出现该键（**不得**序列化成 `chart: null`）
        payload["chart"] = {"type": chart.value}
    return payload


def _table_columns(dimension_label: str, metric: MetricSpec) -> list[dict]:
    """单指标（`table`）的列定义：分类轴 + 数值列（与阶段 4 逐字一致）。"""
    return [
        {"key": "name", "label": dimension_label},
        {"key": "value", "label": f"{metric.label}（{metric.unit}）", "unit": metric.unit},
    ]


def _metric_payload(metric: MetricSpec) -> dict:
    """指标元信息（顶层 `metric` 与 `series.columns[]` 共用同一形状）。"""
    return {
        "code": metric.code.value,
        "label": metric.label,
        "unit": metric.unit,
        "valueType": _value_type(metric),
        "precision": metric.precision,
    }


def _value_type(metric: MetricSpec) -> str:
    """数值类型白名单：计数 / Token → `int`，金额 → `decimal`（前端据此决定是否转数字）。"""
    return "int" if metric.precision == 0 else "decimal"


def _metric_text(metric: MetricSpec) -> str:
    """摘要里的单个指标描述（单指标时与改造前逐字一致）。"""
    return f"{metric.label}（{metric.code.value}，单位：{metric.unit}）"


def _raw_value(row: GroupRow, code: MetricCode, *, multi: bool) -> Any:
    """取某指标的**原始值**：多指标读 `row.values`；单指标兼容只填了 `value` 的行。"""
    if code.value in row.values:
        return row.values[code.value]
    return None if multi else row.value


def fit_result(
    result: GroupResult,
    chart: ChartType | None = None,
    *,
    max_bytes: int | None = None,
) -> tuple[GroupResult, dict] | None:
    """按**最终 JSON 的 UTF-8 字节数**缩减行数，直到载荷不超过 `RESULT_MAX_BYTES`。

    为什么在生成结果之后做：`split_tool_artifact` 的守卫只能整条丢弃 `result`（前端拿不到
    任何数据）。这里改为**少返回几行**，并由调用方基于返回的 `GroupResult` 重新渲染摘要，
    保证 `rows` / `rowCount` / `limit` / `truncated` 与文本口径一致。

    保留规则（不改变指标语义与行内字段）：
    - 时间维度保留**最近**的桶，行序仍是时间正序（与「取最近 N 个」一致）；
    - 其它维度保留**排名靠前**的行，行序仍是主指标的 asc/desc。

    返回 `None` 表示「连 1 行都放不下」（信封本身超预算）：调用方必须显式降级并给出原因，
    不得静默丢结果。行数用**二分**定位，最多 log2(行数) 次序列化，不做逐行重试。
    """
    budget = RESULT_MAX_BYTES if max_bytes is None else max_bytes
    payload = build_result_payload(result, chart)
    if _json_bytes(payload) <= budget:
        return result, payload

    chronological = dimension_spec(result.dimension).chronological
    best: tuple[GroupResult, dict] | None = None
    low, high = 1, len(result.rows)
    while low <= high:
        keep = (low + high) // 2
        candidate = _trim_rows(result, keep, chronological=chronological)
        candidate_payload = build_result_payload(candidate, chart)
        if _json_bytes(candidate_payload) <= budget:
            best = (candidate, candidate_payload)
            low = keep + 1
        else:
            high = keep - 1
    return best


def _trim_rows(result: GroupResult, keep: int, *, chronological: bool) -> GroupResult:
    """保留 `keep` 行（时间维度保留最近的行，其它维度保留排名靠前的行）。"""
    rows = result.rows[-keep:] if chronological else result.rows[:keep]
    dropped = len(result.rows) - len(rows)
    return replace(
        result,
        rows=rows,
        # 生效行数收敛为实际返回行数：保持「truncated=true 时 rowCount == limit」的既有不变式
        limit=len(rows),
        truncated=result.truncated or dropped > 0,
        budget_trimmed=result.budget_trimmed + dropped,
    )


def _json_bytes(payload: dict) -> int:
    """最终 JSON 的 UTF-8 字节数（与 SSE / 落库出口同一序列化方式：ensure_ascii=False）。"""
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def _result_value(metric: MetricSpec, value: Any) -> int | str | None:
    """结构化载荷里的**原始值**：计数 / Token → int；金额 → 字符串（保精度）。

    聚合结果可能是 NULL 时必须**原样返回 `null`**，不得伪装成 0：
    `avg_latency_ms` 在整组都没有延迟数据时就是 NULL（0 毫秒是错误的事实）。
    其余指标在表达式里带 `coalesce(..., 0)`，因此不会走到这里。
    """
    if value is None:
        return None
    if metric.precision == 0:
        return int(value)
    return format(Decimal(str(value)), "f")


def render_result(result: GroupResult) -> str:
    """把查询结果渲染成给模型的可读文本（摘要 + markdown 表格 + 硬约束）。

    多指标时表格为「维度 | 指标A | 指标B …」；排序 / 截断文案一律按**主指标**口径描述。
    """
    metric_specs = _metric_specs_of(result.metrics)
    metric = metric_specs[0]
    multi = len(metric_specs) > 1
    dimension = dimension_spec(result.dimension)
    ascending = result.sort is SortOrder.ASC
    if dimension.chronological:
        order_note = f"仅含有数据的{dimension.label}"
        sort_note = f"按{dimension.label}正序（时间维度固定：取最近 N 个有数据的{dimension.label}）"
    else:
        order_note = "仅含有数据的分组"
        sort_note = f"按{metric.label}{'升序' if ascending else '降序'}"
    lines = [
        "数据查询结果",
        f"- 指标：{'、'.join(_metric_text(spec) for spec in metric_specs)}",
        f"- 维度：{dimension.label}（{dimension.code.value}）",
        f"- 区间：{result.window.label}",
    ]
    # 过滤条件只在真的有用的时候出现（无过滤时不加噪音行）
    if result.filters:
        lines.append(f"- 过滤：{'、'.join(result.filters)}")
    lines.append(f"- 排序：{sort_note}")
    lines.append(f"- 行数：{len(result.rows)} 组（{order_note}）")
    lines.append("")

    if not result.rows:
        lines.append("该区间内没有任何记录：请如实告知用户「该区间无数据」，不要估算或推测。")
        if result.filters:
            # 有过滤却查不到数据时，最可能的原因是条件太窄 —— 明确给出下一步，避免模型编数字
            lines.append("过滤条件可能过窄：可放宽过滤条件或扩大时间范围后重新调用本工具。")
        return "\n".join(lines)

    headers = [dimension.label, *(f"{spec.label}（{spec.unit}）" for spec in metric_specs)]
    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    dropped = 0
    for index, row in enumerate(result.rows):
        cells = [_clip(row.name, NAME_LIMIT)]
        cells.extend(
            format_value(spec, _raw_value(row, spec.code, multi=multi)) for spec in metric_specs
        )
        candidate = "| " + " | ".join(cells) + " |"
        if len("\n".join([*lines, *table, candidate])) > RESULT_TEXT_LIMIT:
            dropped = len(result.rows) - index
            break
        table.append(candidate)
    lines.extend(table)
    lines.append("")

    if result.truncated:
        if dimension.chronological:
            lines.append(
                f"⚠️ 区间内的可用{dimension.label}多于上限，"
                f"仅展示最近 {result.limit} 个有数据的{dimension.label}。"
            )
        else:
            edge = "最低" if ascending else "最高"
            lines.append(
                f"⚠️ 分组数超过上限，仅展示{metric.label}{edge}的 {result.limit} 组。"
            )
    if dropped:
        lines.append(f"⚠️ 表格过长，已省略最后 {dropped} 组。")
    if result.budget_trimmed:
        # 与「数据库行数上限」区分：这是 64 KiB 载荷预算导致的再缩减
        where = "较早的" if dimension.chronological else "排名靠后的"
        lines.append(
            f"⚠️ 结果体积超过上限，已省略{where} {result.budget_trimmed} 个{dimension.label}；"
            "如需完整数据请缩小时间范围后重新调用本工具（降低 limit 只会进一步减少返回量）。"
        )
    lines.append(CITATION_RULE)
    return "\n".join(lines)


def _display_name(value: Any) -> str:
    """分组展示名：空值 / 已删除实体 → 「未知」（不把 NULL 直接抛给模型）。"""
    if value is None:
        return "未知"
    text = str(value).strip()
    return text or "未知"


def _clip(text: str, limit: int) -> str:
    """按字符数截断（超长加省略号），避免超长分组名撑爆上下文。"""
    return text if len(text) <= limit else f"{text[:limit]}…"


__all__ = [
    "CITATION_RULE",
    "DEFAULT_LIMITS",
    "DEFAULT_LIMIT",
    "GroupResult",
    "GroupRow",
    "build_result_payload",
    "build_group_query",
    "clamp_limit",
    "default_limit",
    "fit_result",
    "format_value",
    "render_result",
    "resolve_scope",
    "run_group_query",
]
