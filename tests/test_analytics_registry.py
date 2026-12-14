"""业务数据分析注册表测试（纯函数，不依赖 MySQL / Qdrant / 模型网关）。

守卫四件事：
1. 指标 / 维度白名单与数据模型列一一对应（口径不漂移）；
2. 维度集合与 `usage` 模块的维度语义一致（同源口径，不各说各话）；
3. 时间预设按**业务时区日边界**解析（首尾日不会被截掉半天）；
4. 白名单之外的取值与超跨度区间一律**可读拒绝**（`AnalyticsError`）。

阶段 4 追加：过滤字段白名单（`FILTER_SPECS`）的取值 / 文案 / 归一与拒绝行为。
阶段 5 追加：多指标归一（`resolve_metrics`）与图形建议白名单（`ChartType`）。
阶段 6 追加：派生指标（延迟 / 成功率 / 单次成本）与 hour / week 时间维度。
"""

from datetime import UTC, date, datetime, time, timedelta

import pytest

from app.common.enums import UsageCallType, UsageDimension
from app.core.config import get_settings
from app.modules.ai.analytics.registry import (
    DIMENSIONS,
    FILTER_SPECS,
    MAX_EXTRA_METRICS,
    METRICS,
    AnalyticsError,
    ChartType,
    DataType,
    DimensionCode,
    FilterCode,
    MetricCode,
    SortOrder,
    StatusFilter,
    TimeRangeCode,
    build_filters,
    business_tz,
    business_utc_offset,
    catalog_text,
    dimension_spec,
    metric_spec,
    resolve_metrics,
    resolve_time_range,
)
from app.modules.ai.tooling.registry import BUSINESS_DATA_QUERY_TOOL
from app.modules.ai.tools import build_tools
from app.modules.usage.model import AiUsageRecord

# 北京时间 2026-10-14 11:00（业务时区 Asia/Shanghai）
NOW = datetime(2026, 10, 14, 3, 0, tzinfo=UTC)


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
        "usage_timezone",
    )
    saved = {key: getattr(settings, key) for key in keys}
    yield settings
    for key, value in saved.items():
        setattr(settings, key, value)


# ---- 目录一致性 ----


def test_metric_keys_match_spec_codes() -> None:
    for code, spec in METRICS.items():
        assert spec.code is code
        assert callable(spec.expression)


def test_metric_source_columns_exist_on_model() -> None:
    """声明了来源列的指标必须真的在 `ai_usage_record` 上（防拼错列名后上线才炸）。"""
    for spec in METRICS.values():
        if spec.column is not None:
            assert hasattr(AiUsageRecord, spec.column), spec.column


def test_dimension_keys_and_names_only_reference_whitelisted_tables() -> None:
    """分组键 / 名称表达式只能引用 `ai_usage_record`（organization 名称来自 outerjoin）。

    时间桶（hour / week）是受控函数表达式、不再是裸列，但同样只能落在白名单表上。
    """
    for spec in DIMENSIONS.values():
        for expression in (spec.key(), spec.name()):
            table = getattr(expression, "table", None)
            if table is not None:
                assert table.name in {AiUsageRecord.__tablename__, "sys_organization"}, spec.code
            else:  # 受控函数表达式（hour / week 的时间桶）
                sql = str(expression)
                assert "ai_usage_record." in sql or "sys_organization." in sql, spec.code


def test_dimensions_align_with_usage_dimension_semantics() -> None:
    """除时间维度（hour / day / week）外，其余维度必须与 usage 模块的维度枚举同源。"""
    time_dims = {spec.code.value for spec in DIMENSIONS.values() if spec.chronological}
    ours = {item.value for item in DimensionCode} - time_dims
    assert ours <= set(UsageDimension.values())


def test_organization_dimension_requires_join() -> None:
    assert dimension_spec(DimensionCode.ORGANIZATION).join_organization is True
    assert dimension_spec(DimensionCode.AGENT).join_organization is False


def test_day_dimension_is_chronological() -> None:
    assert dimension_spec(DimensionCode.DAY).chronological is True
    assert dimension_spec(DimensionCode.AGENT).chronological is False


def test_user_and_provider_dimensions_follow_usage_semantics() -> None:
    """新维度必须与 usage 模块同源（键列 / 名称列一一对应），且不是时间维度、不需要 join。"""
    user = dimension_spec(DimensionCode.USER)
    assert (user.label, user.chronological, user.join_organization) == ("用户", False, False)
    assert (user.key().key, user.name().key) == ("user_id", "username")

    provider = dimension_spec(DimensionCode.PROVIDER)
    assert (provider.label, provider.chronological, provider.join_organization) == (
        "模型供应商",
        False,
        False,
    )
    assert (provider.key().key, provider.name().key) == ("provider_id", "provider_code")


def test_unknown_metric_and_dimension_are_rejected() -> None:
    with pytest.raises(AnalyticsError) as metric_exc:
        metric_spec("total_revenue")
    assert "不支持的指标" in str(metric_exc.value)
    assert "total_tokens" in str(metric_exc.value)  # 拒绝原因里要给出可用取值

    with pytest.raises(AnalyticsError) as dimension_exc:
        dimension_spec("department")
    assert "不支持的维度" in str(dimension_exc.value)
    assert "organization" in str(dimension_exc.value)


def test_catalog_text_lists_every_metric_and_dimension() -> None:
    text = catalog_text()
    for code in MetricCode:
        assert code.value in text
    for code in DimensionCode:
        assert code.value in text
    for code in FilterCode:
        assert code.value in text


def test_tool_description_documents_every_metric() -> None:
    """工具描述（给模型看的口径说明）必须覆盖每个已注册指标，防止新增指标后模型不知其含义。"""
    tool = build_tools({"tools": [BUSINESS_DATA_QUERY_TOOL]}, {"n": 0})[0]
    for code in MetricCode:
        assert code.value in (tool.description or ""), code.value


def test_tool_description_documents_dimensions_filters_and_sorts() -> None:
    """维度 / 过滤字段 / 排序取值同样必须写进工具描述（模型只能据此选参数）。"""
    description = build_tools({"tools": [BUSINESS_DATA_QUERY_TOOL]}, {"n": 0})[0].description or ""
    for code in (*DimensionCode, *FilterCode, *TimeRangeCode, *StatusFilter, *SortOrder):
        assert code.value in description, code.value
    for code in UsageCallType:
        assert code.value in description, code.value


# ---- 过滤字段白名单 ----


def test_filter_specs_cover_every_whitelisted_field() -> None:
    assert set(FILTER_SPECS) == set(FilterCode)
    for code, spec in FILTER_SPECS.items():
        assert spec.code is code
        assert spec.label  # 文案与目录都要用，不能为空
        assert callable(spec.condition)
        assert callable(spec.display)


def test_enum_filter_specs_align_with_existing_enums() -> None:
    """枚举类过滤字段不许自造取值：状态只认 1/0，调用类型只认 UsageCallType。"""
    assert FILTER_SPECS[FilterCode.STATUS].enum is StatusFilter
    assert [item.value for item in StatusFilter] == ["success", "failed"]
    assert FILTER_SPECS[FilterCode.CALL_TYPE].enum is UsageCallType
    assert [item.value for item in UsageCallType] == [
        "chat",
        "tool",
        "embedding",
        "summary",
    ]


def test_name_filters_are_absent_until_provided() -> None:
    """空白即「未提供」：`None` / 空串 / 纯空格都不产生过滤条件（与 start_date 口径一致）。"""
    applied = build_filters(agent_name="   ", model_code="", username=None)
    assert applied.conditions == []
    assert applied.labels == []


def test_filter_labels_follow_declaration_order_and_readable_text() -> None:
    applied = build_filters(
        agent_name=" 客服 ",
        organization_name="研发",
        status="failed",
        call_type="tool",
    )
    assert len(applied.conditions) == len(applied.labels) == 4
    assert applied.labels == [
        "Agent 包含「客服」",
        "组织 包含「研发」",
        "状态 = 失败",
        "调用类型 = 工具模式",
    ]


def test_overlong_filter_value_is_rejected_without_truncating() -> None:
    """超长不静默截断：截断会让模型以为过滤生效，实际查的是另一个字符串。"""
    with pytest.raises(AnalyticsError) as exc:
        build_filters(agent_name="客" * 65)
    assert "过滤值过长" in str(exc.value)


def test_unknown_enum_filter_values_are_rejected_with_allowed_values() -> None:
    with pytest.raises(AnalyticsError) as status_exc:
        build_filters(status="失败")  # 中文别名：不猜，直接拒绝
    assert "取值不支持" in str(status_exc.value)
    assert "success、failed" in str(status_exc.value)

    with pytest.raises(AnalyticsError) as call_type_exc:
        build_filters(call_type="rerank")
    assert "chat、tool、embedding、summary" in str(call_type_exc.value)


# ---- 多指标归一与图形建议（阶段 5）----


def test_chart_types_are_whitelisted_and_listed_in_catalog() -> None:
    assert [item.value for item in ChartType] == ["bar", "line", "pie"]
    text = catalog_text()
    for item in ChartType:
        assert item.value in text


def test_dimension_data_type_matches_chronological_flag() -> None:
    """分类轴数据类型与「是否时间维度」必须一致（前端据 `dataType` 选轴）。"""
    for code, spec in DIMENSIONS.items():
        expected = DataType.DATE if spec.chronological else DataType.CATEGORY
        assert spec.data_type is expected, code


def test_resolve_metrics_keeps_primary_first_and_dedupes() -> None:
    """主指标恒在首位；与主指标重复 / 额外指标之间重复都只算一次（不报错）。"""
    assert resolve_metrics(MetricCode.TOTAL_TOKENS) == [MetricCode.TOTAL_TOKENS]
    assert resolve_metrics("total_tokens", []) == [MetricCode.TOTAL_TOKENS]
    assert resolve_metrics(
        MetricCode.TOTAL_TOKENS,
        [MetricCode.INPUT_TOKENS, MetricCode.TOTAL_TOKENS, "input_tokens"],
    ) == [MetricCode.TOTAL_TOKENS, MetricCode.INPUT_TOKENS]


def test_resolve_metrics_accepts_exactly_the_cap() -> None:
    """主指标 + 5 个额外指标正好到达上限，必须放行。"""
    extra = [code for code in MetricCode if code is not MetricCode.AI_CALLS]
    assert len(extra) > MAX_EXTRA_METRICS  # 目录已超过上限，正好 5 个的场景要显式截取
    at_cap = extra[:MAX_EXTRA_METRICS]
    assert resolve_metrics(MetricCode.AI_CALLS, at_cap) == [MetricCode.AI_CALLS, *at_cap]


def test_resolve_metrics_rejects_more_than_the_cap() -> None:
    """去重后仍超上限才拒绝：错误里给出上限与当前个数，模型据此减项重试。"""
    extra = [code for code in MetricCode if code is not MetricCode.AI_CALLS]
    assert resolve_metrics(MetricCode.AI_CALLS, [extra[0], extra[0]]) == [
        MetricCode.AI_CALLS,
        extra[0],
    ]  # 重复项先被去重，不算超限

    with pytest.raises(AnalyticsError) as exc:
        resolve_metrics(MetricCode.AI_CALLS, extra[: MAX_EXTRA_METRICS + 1])
    assert f"额外指标最多 {MAX_EXTRA_METRICS} 个" in str(exc.value)
    assert f"当前 {MAX_EXTRA_METRICS + 1} 个" in str(exc.value)


def test_resolve_metrics_rejects_unknown_code() -> None:
    with pytest.raises(AnalyticsError) as exc:
        resolve_metrics(MetricCode.AI_CALLS, ["total_revenue"])
    assert "不支持的指标" in str(exc.value)


# ---- 派生指标与小时 / 周粒度（阶段 6）----


@pytest.mark.parametrize(
    ("code", "label", "unit", "precision", "column", "fragment"),
    [
        (
            MetricCode.AVG_LATENCY_MS,
            "平均延迟",
            "毫秒",
            0,
            "latency_ms",
            "avg(ai_usage_record.latency_ms)",
        ),
        (MetricCode.SUCCESS_RATE, "成功率", "%", 2, None, "nullif(count(*), "),
        (MetricCode.COST_PER_CALL, "单次成本", "元", 6, None, "nullif(count(*), "),
    ],
)
def test_derived_metric_specs(
    code: MetricCode,
    label: str,
    unit: str,
    precision: int,
    column: str | None,
    fragment: str,
) -> None:
    """派生指标：metadata 正确、来源列如实声明、表达式受控且带 ROUND / NULLIF。"""
    spec = metric_spec(code)
    assert (spec.label, spec.unit, spec.precision) == (label, unit, precision)
    assert spec.column == column
    sql = str(spec.expression())
    assert "round(" in sql.lower()
    assert fragment in sql


def test_avg_latency_does_not_coalesce_to_zero() -> None:
    """平均延迟允许为 NULL：空组不能被伪装成 0 毫秒（其余指标仍 coalesce）。"""
    assert "coalesce" not in str(metric_spec(MetricCode.AVG_LATENCY_MS).expression()).lower()
    assert "coalesce" in str(metric_spec(MetricCode.TOTAL_TOKENS).expression()).lower()


@pytest.mark.parametrize("code", [DimensionCode.HOUR, DimensionCode.DAY, DimensionCode.WEEK])
def test_time_dimensions_are_chronological_and_dated(code: DimensionCode) -> None:
    spec = dimension_spec(code)
    assert spec.chronological is True
    assert spec.data_type is DataType.DATE
    assert spec.join_organization is False


def test_hour_bucket_expression_uses_business_offset() -> None:
    """小时桶按业务时区切：CONVERT_TZ 用数字偏移（不依赖 MySQL 时区表）+ 小时格式。"""
    expression = dimension_spec(DimensionCode.HOUR).key()
    sql = str(expression)
    assert "convert_tz(ai_usage_record.create_time" in sql.lower()
    # 格式化串与时区偏移都是绑定参数（不拼 SQL 字面量）
    params = set(expression.compile().params.values())
    assert "%Y-%m-%d %H:00" in params
    assert business_utc_offset() in params


def test_week_bucket_expression_starts_on_monday() -> None:
    sql = str(dimension_spec(DimensionCode.WEEK).key()).lower()
    assert "timestampadd(day, -weekday(ai_usage_record.usage_date)" in sql


def test_business_utc_offset_shape() -> None:
    """偏移形如 `+08:00`（数字偏移，不能是时区名）。"""
    import re

    assert re.fullmatch(r"[+-]\d{2}:\d{2}", business_utc_offset())


# ---- 时间范围解析 ----


def test_presets_align_to_business_day_boundaries(analytics_settings) -> None:
    tz = business_tz()
    expected_days = {
        TimeRangeCode.TODAY: 1,
        TimeRangeCode.YESTERDAY: 1,
        TimeRangeCode.LAST_7D: 7,
        TimeRangeCode.LAST_30D: 30,
        TimeRangeCode.THIS_MONTH: 14,  # 10-01 ~ 10-14
        TimeRangeCode.LAST_MONTH: 30,  # 09-01 ~ 09-30
    }
    for code, days in expected_days.items():
        window = resolve_time_range(code, now=NOW)
        assert (window.end - window.start).days == days, code
        # 边界必须落在业务时区的 00:00（否则首尾日只覆盖半天）
        assert window.start.astimezone(tz).time() == time.min
        assert window.end.astimezone(tz).time() == time.min

    today = resolve_time_range(TimeRangeCode.TODAY, now=NOW)
    assert today.start_day.isoformat() == "2026-10-14"
    assert today.end_day.isoformat() == "2026-10-14"

    last_month = resolve_time_range(TimeRangeCode.LAST_MONTH, now=NOW)
    assert last_month.start_day.isoformat() == "2026-09-01"
    assert last_month.end_day.isoformat() == "2026-09-30"


def test_last_24h_is_a_true_rolling_window(analytics_settings) -> None:
    """last_24h 不是「今天 + 昨天」，而是精确的 [now - 24h, now)。"""
    now = datetime(2026, 10, 14, 3, 17, 42, 123456, tzinfo=UTC)
    window = resolve_time_range(TimeRangeCode.LAST_24H, now=now)

    assert window.end == now
    assert window.end - window.start == timedelta(hours=24)
    # 业务时区（Asia/Shanghai）11:17:42 结束、前一天 11:17:42 开始，不落在自然日边界
    assert window.start.astimezone(business_tz()).time() != time.min
    assert window.end.astimezone(business_tz()).time() != time.min
    assert window.start_day == date(2026, 10, 13)
    assert window.end_day == date(2026, 10, 14)
    assert "2026-10-13 11:17:42" in window.label
    assert "2026-10-14 11:17:42" in window.label


def test_default_preset_is_last_7d(analytics_settings) -> None:
    window = resolve_time_range(None, now=NOW)
    assert (window.end - window.start).days == 7
    assert "Asia/Shanghai" in window.label


def test_custom_range_is_inclusive_on_both_ends(analytics_settings) -> None:
    window = resolve_time_range(start_date="2026-10-01", end_date="2026-10-03", now=NOW)
    assert window.start_day.isoformat() == "2026-10-01"
    assert window.end_day.isoformat() == "2026-10-03"
    assert (window.end - window.start).days == 3  # 含 3 个自然日


def test_custom_range_requires_both_dates(analytics_settings) -> None:
    with pytest.raises(AnalyticsError) as exc:
        resolve_time_range(start_date="2026-10-01", now=NOW)
    assert "必须同时提供" in str(exc.value)


def test_custom_range_rejects_reversed_dates(analytics_settings) -> None:
    with pytest.raises(AnalyticsError) as exc:
        resolve_time_range(start_date="2026-10-05", end_date="2026-10-01", now=NOW)
    assert "不能早于" in str(exc.value)


def test_custom_range_rejects_bad_format(analytics_settings) -> None:
    with pytest.raises(AnalyticsError) as exc:
        resolve_time_range(start_date="2026/10/01", end_date="2026/10/03", now=NOW)
    assert "YYYY-MM-DD" in str(exc.value)


def test_range_beyond_max_days_is_rejected(analytics_settings) -> None:
    analytics_settings.analytics_max_range_days = 10
    with pytest.raises(AnalyticsError) as exc:
        resolve_time_range(TimeRangeCode.LAST_30D, now=NOW)
    assert "跨度不能超过 10 天" in str(exc.value)


def test_unknown_time_range_is_rejected(analytics_settings) -> None:
    with pytest.raises(AnalyticsError) as exc:
        resolve_time_range("last_quarter", now=NOW)
    assert "不支持的时间范围" in str(exc.value)
