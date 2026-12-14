"""业务数据分析的指标 / 维度 / 时间范围注册表（**唯一真相源**）。

定位：纯代码常量 + 纯函数，**不依赖 langchain、不访问数据库**。
「模型能问什么问题」完全由这里的白名单决定 —— 这正是「不让模型写 SQL」的落点：
指标决定聚合什么，维度决定怎么分组，时间范围决定查哪一段；三者之外的取值一律拒绝。

指标口径（数据源一律 `ai_usage_record`，时间字段一律 `create_time`）：
- **每次 LLM 调用写一条记录**（工具模式一轮对话可能多条），因此 `ai_calls` 是「模型调用次数」，
  不等于「对话次数」；`error_count` = `status=0` 的记录数；
- `total_cost` 由写入时按模型实例单价快照算好（元），此处直接求和；
- 金额列为 Numeric，求和结果仍是 Decimal → 展示时保留小数位（见 `precision`）；
- 派生指标：`avg_latency_ms`（可空，整组无延迟数据时为 NULL）、`success_rate`（百分比 0–100）、
  `cost_per_call`（元，六位小数）——都由受控聚合表达式算出，不接受调用方拼 SQL。

维度口径：与 `usage` 模块的 `UsageDimension` 保持一致（`organization` 需 outerjoin 取当前名称），
额外提供时间维度：`hour`（业务时区小时桶，`CONVERT_TZ` 用数字偏移，不依赖 MySQL 时区表）、
`day`（按写入时预计算的业务自然日 `usage_date` 分组）、`week`（该周周一）。

过滤口径：**扁平白名单字段**（`FILTER_SPECS`）——名称类按快照列「包含」匹配（`autoescape` 转义），
枚举类（状态 / 调用类型）按白名单精确匹配；条件之间一律 AND。过滤只缩小可见数据，不改变数据范围。

多指标口径：`metric` 是**主指标**（决定排序与默认展示权重），`metrics` 是**额外指标**
（去重后最多 `MAX_EXTRA_METRICS` 个）——两者由 `resolve_metrics` 归一为「主指标在前」的唯一列表。

时间范围：除 `last_24h` 外，预设按**业务时区**（`settings.usage_timezone`）解析为精确的本地日边界，
再转成 UTC 半开区间 `[start, end)` —— 这样首尾日不会只覆盖半天（`usage.utils.normalize_range`
用的是「now 往前推 N×24h」的滚动窗口，两者口径不同，故本模块自带解析函数）。
`last_24h` 是显式的滚动窗口 `[now - 24h, now)`，不对齐自然日。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

from sqlalchemy import case, func, select, text

from app.common.enums import UsageCallType
from app.core.config import get_settings
from app.modules.system.organization.model import Organization
from app.modules.usage.model import AiUsageRecord

# 聚合表达式工厂：返回**未加别名**的 SQLAlchemy 聚合表达式
# （每次调用新建，避免跨语句复用；别名由 query.build_group_query 按指标名统一加，
#   形如 metric_total_tokens —— 既避开 SQL 关键字 `value`，也让生成的 SQL 自解释）
ExpressionFactory = Callable[[], Any]

# 数据域标识：写入 `result.source`，供前端 / 审计区分「这份数据来自哪份数据源」。
# 约定：新增数据域 = 新增一个 source 常量（必要时同时登记新的 `ResultKind` 类型）。
DATA_SOURCE = "ai_usage"


class AnalyticsError(ValueError):
    """非白名单指标 / 维度 / 时间范围，或时间区间不合法。

    继承 `ValueError`：调用方（工具）捕获后把 `str(exc)` 作为**可读原因**回给模型，
    让模型能改用合法参数重试，而不是把异常抛到 SSE（那会变成一条 error 事件）。
    """


class MetricCode(StrEnum):
    """可查询指标（阶段 1：平台自有 AI 用量）。"""

    AI_CALLS = "ai_calls"
    INPUT_TOKENS = "input_tokens"
    OUTPUT_TOKENS = "output_tokens"
    TOTAL_TOKENS = "total_tokens"
    TOTAL_COST = "total_cost"
    ERROR_COUNT = "error_count"
    AVG_LATENCY_MS = "avg_latency_ms"
    SUCCESS_RATE = "success_rate"
    COST_PER_CALL = "cost_per_call"


class DimensionCode(StrEnum):
    """可分组维度（`hour` / `day` / `week` 为时间维度，排序语义与其它维度不同）。"""

    AGENT = "agent"
    MODEL = "model"
    ORGANIZATION = "organization"
    USER = "user"
    PROVIDER = "provider"
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"


class TimeRangeCode(StrEnum):
    """时间范围预设（业务时区自然日；`last_24h` 为滚动窗口）。"""

    TODAY = "today"
    YESTERDAY = "yesterday"
    LAST_24H = "last_24h"
    LAST_7D = "last_7d"
    LAST_30D = "last_30d"
    THIS_MONTH = "this_month"
    LAST_MONTH = "last_month"


class FilterCode(StrEnum):
    """可过滤字段（白名单）。

    命名刻意取**快照列语义**（`agent_name` / `model_code` / …）而不是 `agent` / `model` 这类短词：
    短词与 `DimensionCode` 的取值同名，容易让模型把「按什么分组」和「过滤谁」混起来。
    """

    AGENT_NAME = "agent_name"
    MODEL_CODE = "model_code"
    ORGANIZATION_NAME = "organization_name"
    PROVIDER_CODE = "provider_code"
    USERNAME = "username"
    STATUS = "status"
    CALL_TYPE = "call_type"


class StatusFilter(StrEnum):
    """成功 / 失败过滤（与 `ai_usage_record.status` 的 `1` / `0` **精确**对应）。

    只给这两个取值：状态列只有 0 / 1，不给「其它」兜底 —— 任何模糊归类都会让统计口径悄悄漂移。
    """

    SUCCESS = "success"
    FAILED = "failed"


class SortOrder(StrEnum):
    """排序方向（**仅作用于非时间维度**；`day` 固定「取最近 N 个 + 按时间正序展示」）。"""

    DESC = "desc"
    ASC = "asc"


class ChartType(StrEnum):
    """模型**建议**的图形类型（写进 `result.chart.type`）。

    只是展示建议：后端不做兼容性校验（`pie` 配多系列等由前端降级），也不参与任何取数逻辑。
    """

    BAR = "bar"
    LINE = "line"
    PIE = "pie"


class DataType(StrEnum):
    """分类轴的数据类型（`series` 载荷的 `dimension.dataType`，供前端选轴 / 选图）。"""

    DATE = "date"
    CATEGORY = "category"


# 额外指标上限（不含主指标）：1 + 5 = 最多 6 个指标，够画堆叠柱 / 多折线，也不会把载荷撑爆
MAX_EXTRA_METRICS = 5

# 图形建议的中文名（`catalog_text` 用，让模型知道能填什么）
_CHART_LABELS: dict[ChartType, str] = {
    ChartType.BAR: "柱状图",
    ChartType.LINE: "折线图",
    ChartType.PIE: "饼图",
}


# 过滤值长度上限：名称快照列最长 255，但过长的过滤值只会拖慢 LIKE 且没有意义
# （截断比拒绝更危险：模型会以为过滤生效了，实际查的是另一个字符串）
FILTER_VALUE_MAX_LEN = 64

# 枚举类过滤字段的取值 → 列值 / 展示名（与 usage 模块的语义一一对应，不新增取值体系）
_STATUS_COLUMN_VALUES: dict[StatusFilter, int] = {
    StatusFilter.SUCCESS: 1,
    StatusFilter.FAILED: 0,
}
_STATUS_LABELS: dict[StatusFilter, str] = {
    StatusFilter.SUCCESS: "成功",
    StatusFilter.FAILED: "失败",
}
_CALL_TYPE_LABELS: dict[UsageCallType, str] = {
    UsageCallType.CHAT: "对话",
    UsageCallType.TOOL: "工具模式",
    UsageCallType.EMBEDDING: "向量化",
    UsageCallType.SUMMARY: "摘要",
}


@dataclass(frozen=True)
class MetricSpec:
    """指标元数据（口径写在 label / unit / column 上，供展示、提示词与校验共用）。"""

    code: MetricCode
    label: str
    unit: str
    precision: int
    # 直接来源列名；None = 派生指标（count(*) / status 计数），无单一来源列
    column: str | None
    expression: ExpressionFactory


@dataclass(frozen=True)
class DimensionSpec:
    """维度元数据：分组键 + 展示名。"""

    code: DimensionCode
    label: str
    key: ExpressionFactory
    name: ExpressionFactory
    # 组织维度需 outerjoin sys_organization 取当前名称（被删组织名称为 NULL）
    join_organization: bool = False
    # 时间维度：按时间**倒序**取最近 N 个（其余维度按指标降序）
    chronological: bool = False
    # 分类轴的数据类型（与 `chronological` 必须一致：时间维度 = date，其余 = category）
    data_type: DataType = DataType.CATEGORY


@dataclass(frozen=True)
class FilterSpec:
    """一个可过滤字段：**条件构造与展示文案同源**（避免 SQL 与文案各说各话）。"""

    code: FilterCode
    label: str
    # 入参是已归一（去空白）的字符串，返回 SQLAlchemy 布尔表达式（白名单列 + 白名单匹配方式）
    condition: Callable[[str], Any]
    # 同一取值 → 给模型 / 审计 / 前端看的文案（如 `Agent 包含「客服」`）
    display: Callable[[str], str]
    # 枚举类字段：取值必须命中的白名单（None = 名称类，只做长度校验）
    enum: type[StrEnum] | None = None


def _count_all() -> Any:
    """记录数（每次模型调用一条 → 模型调用次数）。"""
    return func.count()


def _sum_column(column: Any) -> ExpressionFactory:
    """求和表达式工厂（空集返回 0，避免模型看到 null）。"""
    return lambda: func.coalesce(func.sum(column), 0)


def _sum_errors() -> Any:
    """失败调用次数（status=0：网关异常 / 客户端取消等）。"""
    return func.coalesce(func.sum(case((AiUsageRecord.status == 0, 1), else_=0)), 0)


def _avg_latency_ms() -> Any:
    """平均延迟（毫秒）。

    刻意**不** `coalesce`：`latency_ms` 可空，整组都没有延迟数据时结果应为 NULL
    （返回 `null`），而不是伪装成 0 毫秒。
    """
    return func.round(func.avg(AiUsageRecord.latency_ms), 0)


def _success_rate() -> Any:
    """成功率（百分比 0–100，两位小数）。

    分子只数 `status=1`，分母是该分组全部记录；`NULLIF` 防零除（分组结果里不会出现，
    但保留防御语义：分母为 0 → NULL 而不是报错）。
    """
    success = func.coalesce(func.sum(case((AiUsageRecord.status == 1, 1), else_=0)), 0)
    return func.round(100 * success / func.nullif(func.count(), 0), 2)


def _cost_per_call() -> Any:
    """单次成本（元，六位小数）：成本总额 / 调用次数，零除返回 NULL。"""
    total_cost = func.coalesce(func.sum(AiUsageRecord.total_cost), 0)
    return func.round(total_cost / func.nullif(func.count(), 0), 6)


def business_utc_offset() -> str:
    """业务时区在**查询时刻**的 UTC 偏移（如 `+08:00`），供 MySQL `CONVERT_TZ` 使用。

    用数字偏移而不是时区名：`CONVERT_TZ(dt, '+00:00', '+08:00')` 不依赖 MySQL 时区表
    （生产环境常常没导入）。整个查询区间共用一个偏移：跨 DST 的时区会有一小时级偏差，
    当前部署 `Asia/Shanghai` 无 DST，不受影响（已在接口文档写明）。
    """
    offset = datetime.now(UTC).astimezone(business_tz()).utcoffset() or timedelta(0)
    total_minutes = int(offset.total_seconds()) // 60
    sign = "+" if total_minutes >= 0 else "-"
    total_minutes = abs(total_minutes)
    return f"{sign}{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def _local_hour() -> Any:
    """业务时区的小时桶，桶名形如 `2026-10-14 13:00`（字符串字典序 = 时间序）。"""
    return func.date_format(
        func.convert_tz(AiUsageRecord.create_time, "+00:00", business_utc_offset()),
        "%Y-%m-%d %H:00",
    )


def _week_start() -> Any:
    """业务周的周一（`WEEKDAY` 周一=0；`TIMESTAMPADD` 允许 INTERVAL 用表达式）。"""
    return func.timestampadd(
        text("DAY"), -func.weekday(AiUsageRecord.usage_date), AiUsageRecord.usage_date
    )


METRICS: dict[MetricCode, MetricSpec] = {
    MetricCode.AI_CALLS: MetricSpec(
        code=MetricCode.AI_CALLS,
        label="模型调用次数",
        unit="次",
        precision=0,
        column=None,
        expression=_count_all,
    ),
    MetricCode.INPUT_TOKENS: MetricSpec(
        code=MetricCode.INPUT_TOKENS,
        label="输入 Token",
        unit="token",
        precision=0,
        column="input_tokens",
        expression=_sum_column(AiUsageRecord.input_tokens),
    ),
    MetricCode.OUTPUT_TOKENS: MetricSpec(
        code=MetricCode.OUTPUT_TOKENS,
        label="输出 Token",
        unit="token",
        precision=0,
        column="output_tokens",
        expression=_sum_column(AiUsageRecord.output_tokens),
    ),
    MetricCode.TOTAL_TOKENS: MetricSpec(
        code=MetricCode.TOTAL_TOKENS,
        label="Token 总量",
        unit="token",
        precision=0,
        column="total_tokens",
        expression=_sum_column(AiUsageRecord.total_tokens),
    ),
    MetricCode.TOTAL_COST: MetricSpec(
        code=MetricCode.TOTAL_COST,
        label="调用成本",
        unit="元",
        precision=2,
        column="total_cost",
        expression=_sum_column(AiUsageRecord.total_cost),
    ),
    MetricCode.ERROR_COUNT: MetricSpec(
        code=MetricCode.ERROR_COUNT,
        label="失败调用次数",
        unit="次",
        precision=0,
        column=None,
        expression=_sum_errors,
    ),
    MetricCode.AVG_LATENCY_MS: MetricSpec(
        code=MetricCode.AVG_LATENCY_MS,
        label="平均延迟",
        unit="毫秒",
        precision=0,
        column="latency_ms",
        expression=_avg_latency_ms,
    ),
    MetricCode.SUCCESS_RATE: MetricSpec(
        code=MetricCode.SUCCESS_RATE,
        label="成功率",
        unit="%",
        precision=2,
        column=None,
        expression=_success_rate,
    ),
    MetricCode.COST_PER_CALL: MetricSpec(
        code=MetricCode.COST_PER_CALL,
        label="单次成本",
        unit="元",
        precision=6,
        column=None,
        expression=_cost_per_call,
    ),
}


DIMENSIONS: dict[DimensionCode, DimensionSpec] = {
    DimensionCode.AGENT: DimensionSpec(
        code=DimensionCode.AGENT,
        label="Agent",
        key=lambda: AiUsageRecord.agent_id,
        name=lambda: AiUsageRecord.agent_name,
    ),
    DimensionCode.MODEL: DimensionSpec(
        code=DimensionCode.MODEL,
        label="模型",
        key=lambda: AiUsageRecord.model_instance_id,
        name=lambda: AiUsageRecord.model_code,
    ),
    DimensionCode.ORGANIZATION: DimensionSpec(
        code=DimensionCode.ORGANIZATION,
        label="组织",
        key=lambda: AiUsageRecord.organization_id,
        name=lambda: Organization.name,
        join_organization=True,
    ),
    DimensionCode.USER: DimensionSpec(
        code=DimensionCode.USER,
        label="用户",
        key=lambda: AiUsageRecord.user_id,
        name=lambda: AiUsageRecord.username,
    ),
    DimensionCode.PROVIDER: DimensionSpec(
        code=DimensionCode.PROVIDER,
        label="模型供应商",
        key=lambda: AiUsageRecord.provider_id,
        name=lambda: AiUsageRecord.provider_code,
    ),
    DimensionCode.HOUR: DimensionSpec(
        code=DimensionCode.HOUR,
        label="小时",
        key=_local_hour,
        name=_local_hour,
        chronological=True,
        data_type=DataType.DATE,
    ),
    DimensionCode.DAY: DimensionSpec(
        code=DimensionCode.DAY,
        label="日期",
        key=lambda: AiUsageRecord.usage_date,
        name=lambda: AiUsageRecord.usage_date,
        chronological=True,
        data_type=DataType.DATE,
    ),
    DimensionCode.WEEK: DimensionSpec(
        code=DimensionCode.WEEK,
        label="周",
        key=_week_start,
        name=_week_start,
        chronological=True,
        data_type=DataType.DATE,
    ),
}


def _contains(column: Any) -> Callable[[str], Any]:
    """名称「包含」匹配。

    `autoescape=True` 是必须的：否则用户输入里的 `%` / `_` 会被当成通配符
    （`%` 能匹配任意内容 → 过滤条件被悄悄放大），故按字面量匹配并转义。
    """
    return lambda value: column.contains(value, autoescape=True)


def _contains_label(label: str) -> Callable[[str], str]:
    return lambda value: f"{label} 包含「{value}」"


def _status_condition(value: str) -> Any:
    return AiUsageRecord.status == _STATUS_COLUMN_VALUES[StatusFilter(value)]


def _status_display(value: str) -> str:
    return f"状态 = {_STATUS_LABELS[StatusFilter(value)]}"


def _call_type_condition(value: str) -> Any:
    return AiUsageRecord.call_type == UsageCallType(value).value


def _call_type_display(value: str) -> str:
    return f"调用类型 = {_CALL_TYPE_LABELS[UsageCallType(value)]}"


def _organization_contains(value: str) -> Any:
    """组织按**当前名称**过滤（与 `organization` 维度的展示名同源：outerjoin sys_organization）。

    用子查询而不是再 join 一次：分组语句的 join 结构由维度决定（只有组织维度才 join），
    过滤不该改变它。`ai_usage_record.organization_id` 建过索引，子查询同样只走白名单列。
    """
    return AiUsageRecord.organization_id.in_(
        select(Organization.id).where(Organization.name.contains(value, autoescape=True))
    )


# 可过滤字段（唯一真相源）：键顺序 = 文案与条件的输出顺序（`build_filters` 按此遍历）
FILTER_SPECS: dict[FilterCode, FilterSpec] = {
    FilterCode.AGENT_NAME: FilterSpec(
        code=FilterCode.AGENT_NAME,
        label="Agent 名称",
        condition=_contains(AiUsageRecord.agent_name),
        display=_contains_label("Agent"),
    ),
    FilterCode.MODEL_CODE: FilterSpec(
        code=FilterCode.MODEL_CODE,
        label="模型标识",
        condition=_contains(AiUsageRecord.model_code),
        display=_contains_label("模型"),
    ),
    FilterCode.ORGANIZATION_NAME: FilterSpec(
        code=FilterCode.ORGANIZATION_NAME,
        label="组织名称",
        condition=_organization_contains,
        display=_contains_label("组织"),
    ),
    FilterCode.PROVIDER_CODE: FilterSpec(
        code=FilterCode.PROVIDER_CODE,
        label="供应商编码",
        condition=_contains(AiUsageRecord.provider_code),
        display=_contains_label("模型供应商"),
    ),
    FilterCode.USERNAME: FilterSpec(
        code=FilterCode.USERNAME,
        label="用户名",
        condition=_contains(AiUsageRecord.username),
        display=_contains_label("用户"),
    ),
    FilterCode.STATUS: FilterSpec(
        code=FilterCode.STATUS,
        label="状态",
        condition=_status_condition,
        display=_status_display,
        enum=StatusFilter,
    ),
    FilterCode.CALL_TYPE: FilterSpec(
        code=FilterCode.CALL_TYPE,
        label="调用类型",
        condition=_call_type_condition,
        display=_call_type_display,
        enum=UsageCallType,
    ),
}


class AppliedFilters(NamedTuple):
    """一次查询已生效的过滤条件：SQL 条件与展示文案**同序同源**。

    用带名字的二元组而不是两个 `list` 参数：`conditions`（喂给查询构造器）与 `labels`
    （喂给渲染 / 载荷 / 审计）长得一样但语义完全不同，混用会静默查错东西。
    """

    conditions: list[Any]
    labels: list[str]


@dataclass(frozen=True)
class TimeWindow:
    """查询区间：UTC 半开 `[start, end)` + 业务时区日期跨度用于展示与审计。

    `last_24h` 是滚动窗口，`start_day` / `end_day` 只表示覆盖到的两个日期；
    其余预设的 `end_day` 是包含在区间内的最后一个自然日。
    """

    start: datetime
    end: datetime
    start_day: date
    end_day: date
    label: str


def metric_spec(code: MetricCode | str) -> MetricSpec:
    """按白名单取指标元数据；非白名单取值抛 `AnalyticsError`（可读原因）。"""
    try:
        key = MetricCode(code)
    except ValueError:
        raise AnalyticsError(
            f"不支持的指标：{code}（可用：{', '.join(item.value for item in MetricCode)}）"
        ) from None
    return METRICS[key]


def dimension_spec(code: DimensionCode | str) -> DimensionSpec:
    """按白名单取维度元数据；非白名单取值抛 `AnalyticsError`（可读原因）。"""
    try:
        key = DimensionCode(code)
    except ValueError:
        raise AnalyticsError(
            f"不支持的维度：{code}（可用：{', '.join(item.value for item in DimensionCode)}）"
        ) from None
    return DIMENSIONS[key]


def resolve_metrics(
    metric: MetricCode | str,
    metrics: Sequence[MetricCode | str] | None = None,
) -> list[MetricCode]:
    """把「主指标 + 额外指标」归一成**有序、去重、受上限约束**的指标列表。

    约定（与工具 docstring 逐字对齐，模型据此理解入参含义）：
    - 主指标 `metric` 恒在首位（排序依据），额外指标 `metrics` 按**首次出现顺序**排列；
    - 与主指标重复、或额外指标之间重复的项**去重忽略**（模型重复列一次不算错误）；
    - 额外指标最多 `MAX_EXTRA_METRICS` 个（即最多 1 + 5 = 6 个指标），超限抛 `AnalyticsError`；
    - 非白名单指标码抛 `AnalyticsError`（可读原因里给出可用取值）；
    - 校验是**纯函数**：调用方必须在开库 / 执行查询之前调用，保证非法入参不触库。
    """
    ordered = [metric_spec(metric).code]
    for item in metrics or ():
        code = metric_spec(item).code
        if code not in ordered:
            ordered.append(code)
    extra = len(ordered) - 1
    if extra > MAX_EXTRA_METRICS:
        listed = "、".join(code.value for code in ordered[1:])
        raise AnalyticsError(
            f"额外指标最多 {MAX_EXTRA_METRICS} 个（不含主指标），当前 {extra} 个：{listed}"
        )
    return ordered


def _normalize_filter_value(spec: FilterSpec, value: Any) -> str | None:
    """归一单个过滤值：空白 → `None`（按未提供处理），否则做白名单 / 长度校验。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if spec.enum is None:
        if len(text) > FILTER_VALUE_MAX_LEN:
            raise AnalyticsError(
                f"{spec.label}的过滤值过长（最多 {FILTER_VALUE_MAX_LEN} 个字符）：{text[:20]}…"
            )
        return text
    try:
        return spec.enum(text).value
    except ValueError:
        allowed = "、".join(item.value for item in spec.enum)
        raise AnalyticsError(f"{spec.label}取值不支持：{value}（可用：{allowed}）") from None


def build_filters(
    *,
    agent_name: str | None = None,
    model_code: str | None = None,
    organization_name: str | None = None,
    provider_code: str | None = None,
    username: str | None = None,
    status: StatusFilter | str | None = None,
    call_type: UsageCallType | str | None = None,
) -> AppliedFilters:
    """把过滤入参归一成 `AppliedFilters(conditions, labels)` —— **同序同源**，供查询与载荷复用。

    约定：
    - **空白即未提供**（`None` / `""` / 纯空格都不算过滤条件），与 `start_date` 的处理一致；
    - 名称类值超 `FILTER_VALUE_MAX_LEN` 直接拒绝（可读原因），不静默截断；
    - 枚举类取值走白名单，未知取值（如模型传中文「失败」）同样拒绝并给出可用取值；
    - 多个条件之间一律 **AND**（本函数不提供 OR 的表达方式）；
    - 输出顺序 = `FilterCode` 的声明顺序，与工具参数顺序一致。
    """
    provided: dict[FilterCode, Any] = {
        FilterCode.AGENT_NAME: agent_name,
        FilterCode.MODEL_CODE: model_code,
        FilterCode.ORGANIZATION_NAME: organization_name,
        FilterCode.PROVIDER_CODE: provider_code,
        FilterCode.USERNAME: username,
        FilterCode.STATUS: status,
        FilterCode.CALL_TYPE: call_type,
    }
    conditions: list[Any] = []
    labels: list[str] = []
    for code in FilterCode:
        spec = FILTER_SPECS[code]
        text = _normalize_filter_value(spec, provided[code])
        if text is None:
            continue
        conditions.append(spec.condition(text))
        labels.append(spec.display(text))
    return AppliedFilters(conditions=conditions, labels=labels)


def catalog_text() -> str:
    """指标 / 维度 / 过滤字段 / 图形的可读清单（用于拒绝原因，让模型知道可以改用什么）。"""
    metrics = "、".join(f"{item.value}={spec.label}" for item, spec in METRICS.items())
    dimensions = "、".join(f"{item.value}={spec.label}" for item, spec in DIMENSIONS.items())
    filters = "、".join(f"{item.value}={spec.label}" for item, spec in FILTER_SPECS.items())
    charts = "、".join(f"{item.value}={_CHART_LABELS[item]}" for item in ChartType)
    return (
        f"可用指标：{metrics}；可用维度：{dimensions}；"
        f"可用过滤字段：{filters}；可用图形：{charts}"
    )


def business_tz() -> ZoneInfo:
    """业务时区（与用量统计的「自然日」口径同源）。"""
    return ZoneInfo(get_settings().usage_timezone)


def _local_midnight(day: date, tz: ZoneInfo) -> datetime:
    """业务时区某日 00:00 → UTC（半开区间边界统一用 UTC 表示）。"""
    return datetime.combine(day, time.min, tzinfo=tz).astimezone(UTC)


def _month_start(day: date) -> date:
    return day.replace(day=1)


def _prev_month_start(day: date) -> date:
    first = _month_start(day)
    return _month_start(first - timedelta(days=1))


def _parse_day(value: str | None, field: str) -> date | None:
    """解析 `YYYY-MM-DD`；空串按「未提供」处理，格式非法抛 `AnalyticsError`。"""
    if value is None or not str(value).strip():
        return None
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise AnalyticsError(f"{field} 需为 YYYY-MM-DD 格式的日期，实际收到：{value}") from None


def _preset_days(code: TimeRangeCode, today: date) -> tuple[date, date]:
    """预设 → (首个自然日, 末个自然日)，**两端都含**。

    `last_24h` 不是自然日区间，由 `resolve_time_range` 单独处理，不进入本函数。
    """
    if code is TimeRangeCode.TODAY:
        return today, today
    if code is TimeRangeCode.YESTERDAY:
        yesterday = today - timedelta(days=1)
        return yesterday, yesterday
    if code is TimeRangeCode.LAST_7D:
        return today - timedelta(days=6), today
    if code is TimeRangeCode.LAST_30D:
        return today - timedelta(days=29), today
    if code is TimeRangeCode.THIS_MONTH:
        return _month_start(today), today
    if code is TimeRangeCode.LAST_MONTH:
        start = _prev_month_start(today)
        return start, _month_start(today) - timedelta(days=1)
    raise AnalyticsError(f"不支持的时间范围：{code}")


def resolve_time_range(
    code: TimeRangeCode | str | None = None,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    now: datetime | None = None,
) -> TimeWindow:
    """解析查询区间（业务时区自然日 → UTC 半开区间）。

    优先级：显式 `start_date` / `end_date`（**两端都含**，需成对提供）优先于 `code` 预设；
    两者都没给时用 `last_7d`。跨度超过 `analytics_max_range_days` 直接拒绝（防全表扫描）。
    `last_24h` 是**真正的滚动窗口** `[now - 24h, now)`，不按自然日对齐；其余预设仍按业务时区
    自然日边界解析。`now` 仅供测试注入（默认取当前 UTC 时刻）。
    """
    settings = get_settings()
    tz = business_tz()
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    today = moment.astimezone(tz).date()

    custom_start = _parse_day(start_date, "start_date")
    custom_end = _parse_day(end_date, "end_date")
    if (custom_start is None) != (custom_end is None):
        raise AnalyticsError("start_date 与 end_date 必须同时提供（格式 YYYY-MM-DD）")

    if custom_start is not None and custom_end is not None:
        if custom_end < custom_start:
            raise AnalyticsError("end_date 不能早于 start_date")
        start_day, end_day = custom_start, custom_end
        start = _local_midnight(start_day, tz)
        end = _local_midnight(end_day + timedelta(days=1), tz)
        label = f"{start_day.isoformat()} ~ {end_day.isoformat()}（{settings.usage_timezone}）"
    else:
        if code is None or (isinstance(code, str) and not code.strip()):
            preset = TimeRangeCode.LAST_7D
        else:
            try:
                preset = TimeRangeCode(code)
            except ValueError:
                raise AnalyticsError(
                    f"不支持的时间范围：{code}"
                    f"（可用：{', '.join(item.value for item in TimeRangeCode)}）"
                ) from None
        if preset is TimeRangeCode.LAST_24H:
            # 滚动窗口：结束时刻取当前时刻，起点严格往前推 24 小时。
            # 这里刻意不做自然日对齐，否则会变成「今天 + 昨天」两整天。
            end = moment
            start = end - timedelta(hours=24)
            local_start = start.astimezone(tz)
            local_end = end.astimezone(tz)
            start_day, end_day = local_start.date(), local_end.date()
            label = (
                f"{local_start:%Y-%m-%d %H:%M:%S} ~ "
                f"{local_end:%Y-%m-%d %H:%M:%S}（{settings.usage_timezone}）"
            )
        else:
            start_day, end_day = _preset_days(preset, today)
            start = _local_midnight(start_day, tz)
            end = _local_midnight(end_day + timedelta(days=1), tz)
            label = f"{start_day.isoformat()} ~ {end_day.isoformat()}（{settings.usage_timezone}）"

    if (end - start) > timedelta(days=settings.analytics_max_range_days):
        raise AnalyticsError(
            f"查询时间跨度不能超过 {settings.analytics_max_range_days} 天，"
            f"当前为 {(end - start).days} 天"
        )
    return TimeWindow(
        start=start,
        end=end,
        start_day=start_day,
        end_day=end_day,
        label=label,
    )
