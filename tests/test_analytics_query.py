"""受控查询构造器与渲染测试（假会话记录语句，不连 MySQL）。

守卫「模型不能写 SQL」的四条硬约束：
1. 语句只含白名单列 / 维度（不存在调用方传入列名的通道）；
2. 排序与截断语义正确（普通维度按指标降序；时间维度按时间倒序取最近 N 个，展示时正序）；
3. 数据范围只能由服务端注入，且取不到身份时**拒绝执行**；
4. 超时 / 空结果 / 截断都有明确行为（超时抛 TimeoutError，空结果显式说明）。
"""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from app.core.config import get_settings
from app.modules.ai.analytics import query as analytics_query
from app.modules.ai.analytics.query import (
    GroupResult,
    GroupRow,
    build_group_query,
    clamp_limit,
    format_value,
    render_result,
    resolve_scope,
    run_group_query,
)
from app.modules.ai.analytics.registry import (
    AnalyticsError,
    DimensionCode,
    MetricCode,
    SortOrder,
    StatusFilter,
    build_filters,
    metric_spec,
    resolve_time_range,
)

WINDOW = resolve_time_range(
    start_date="2026-10-08", end_date="2026-10-14", now=datetime(2026, 10, 14, 3, 0, tzinfo=UTC)
)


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


class _FakeResult:
    """`db.execute()` 的返回值替身：只实现 `.all()`。"""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class RecordingSession:
    """假会话：记录语句并返回预设行；`delay` 用于验证超时。"""

    def __init__(self, rows: list[tuple[Any, ...]] | None = None, delay: float = 0.0) -> None:
        self.rows = list(rows or [])
        self.delay = delay
        self.statements: list[Any] = []

    async def execute(self, stmt: Any) -> _FakeResult:
        self.statements.append(stmt)
        if self.delay:
            await asyncio.sleep(self.delay)
        return _FakeResult(self.rows)


# ---- 语句构造 ----


def test_query_only_selects_whitelisted_columns() -> None:
    stmt = build_group_query(
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.MODEL,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=20,
    )
    sql = str(stmt)
    assert "sum(ai_usage_record.total_tokens)" in sql
    assert "ai_usage_record.model_instance_id" in sql
    assert "ai_usage_record.model_code" in sql
    assert "ai_usage_record.create_time" in sql


def test_order_by_selected_metric_desc() -> None:
    stmt = build_group_query(
        metric=MetricCode.TOTAL_COST,
        dimension=DimensionCode.AGENT,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=5,
    )
    order = str(stmt).split("ORDER BY")[-1]
    assert "metric_total_cost" in order
    assert "DESC" in order.upper()
    # 排序别名与选中指标的聚合表达式必须同时出现在语句里（防止排到别的指标上）
    assert "sum(ai_usage_record.total_cost)" in str(stmt)


def test_day_dimension_orders_by_usage_date_desc() -> None:
    stmt = build_group_query(
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.DAY,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=5,
    )
    order = str(stmt).split("ORDER BY")[-1]
    assert "ai_usage_record.usage_date DESC" in order


def test_organization_dimension_outer_joins_organization_table() -> None:
    stmt = build_group_query(
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.ORGANIZATION,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=5,
    )
    sql = str(stmt)
    assert "LEFT OUTER JOIN sys_organization" in sql
    assert "sys_organization.name" in sql


def test_scope_filter_is_injected_only_when_not_global() -> None:
    scoped = build_group_query(
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.AGENT,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=uuid4(),
        limit=5,
    )
    global_stmt = build_group_query(
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.AGENT,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=5,
    )
    assert "ai_usage_record.user_id =" in str(scoped)
    assert "ai_usage_record.user_id =" not in str(global_stmt)


def test_unknown_dimension_is_rejected_before_touching_db() -> None:
    session = RecordingSession()
    with pytest.raises(AnalyticsError):
        build_group_query(
            metric=MetricCode.AI_CALLS,
            dimension="department",
            start=WINDOW.start,
            end=WINDOW.end,
            scope_user_id=None,
            limit=5,
        )
    assert session.statements == []


# ---- 上限夹紧与截断 ----


def test_clamp_limit_defaults_and_caps(analytics_settings) -> None:
    analytics_settings.analytics_max_rows = 50
    assert clamp_limit(None) == analytics_query.DEFAULT_LIMIT
    assert clamp_limit(5) == 5
    assert clamp_limit(999) == 50
    assert clamp_limit(0) == 1
    assert clamp_limit(-3) == 1


async def test_limit_is_clamped_into_statement_and_result(analytics_settings) -> None:
    analytics_settings.analytics_max_rows = 3
    # 行序与 SELECT 一致：[0]=分组展示名，[1]=聚合值
    session = RecordingSession(rows=[("甲方", 10)])
    result = await run_group_query(
        session,
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        scope_user_id=None,
        limit=999,
    )
    assert result.limit == 3
    assert result.truncated is False
    assert session.statements[0]._limit == 4  # 多取一行用于判定截断


async def test_truncation_is_flagged_and_extra_row_is_dropped() -> None:
    session = RecordingSession(rows=[("A", 3), ("B", 2), ("C", 1)])
    result = await run_group_query(
        session,
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        scope_user_id=None,
        limit=2,
    )
    assert result.truncated is True
    assert [row.name for row in result.rows] == ["A", "B"]


async def test_day_rows_are_reversed_to_chronological_order() -> None:
    """时间维度按时间倒序取「最近 N 个」，返回时反转为正序（便于读趋势）。"""
    session = RecordingSession(
        rows=[
            (datetime(2026, 10, 14).date(), 30),
            (datetime(2026, 10, 13).date(), 20),
        ]
    )
    result = await run_group_query(
        session,
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.DAY,
        window=WINDOW,
        scope_user_id=None,
        limit=2,
    )
    assert [row.name for row in result.rows] == ["2026-10-13", "2026-10-14"]
    assert [row.value for row in result.rows] == [20, 30]


async def test_query_timeout_is_enforced(analytics_settings) -> None:
    analytics_settings.analytics_timeout_s = 0.01
    session = RecordingSession(rows=[], delay=0.5)
    with pytest.raises(TimeoutError):
        await run_group_query(
            session,
            metric=MetricCode.AI_CALLS,
            dimension=DimensionCode.AGENT,
            window=WINDOW,
            scope_user_id=None,
            limit=5,
        )


# ---- 数据范围 ----


async def test_scope_rejects_missing_identity() -> None:
    """取不到用户身份时必须拒绝（测试运行 / 后台任务不能查全站数据）。"""
    with pytest.raises(AnalyticsError) as exc:
        await resolve_scope(RecordingSession(), None)
    assert "无法识别当前用户" in str(exc.value)


# ---- 数值格式化与渲染 ----


def test_format_value_uses_thousands_separator_and_money_precision() -> None:
    assert format_value(metric_spec(MetricCode.TOTAL_TOKENS), 1234567) == "1,234,567"
    assert format_value(metric_spec(MetricCode.TOTAL_COST), Decimal("12.3456")) == "12.35"
    assert format_value(metric_spec(MetricCode.AI_CALLS), None) == "-"


def test_render_contains_summary_table_and_citation_rule() -> None:
    result = GroupResult(
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.MODEL,
        window=WINDOW,
        rows=[GroupRow(name="deepseek-v4-flash", value=1234567)],
        limit=20,
    )
    text = render_result(result)
    assert "数据查询结果" in text
    assert "Token 总量" in text
    assert "| 模型 | Token 总量（token） |" in text
    assert "| deepseek-v4-flash | 1,234,567 |" in text
    assert analytics_query.CITATION_RULE in text
    assert WINDOW.label in text


def test_render_marks_truncation_and_long_table() -> None:
    result = GroupResult(
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        rows=[GroupRow(name="x" * 60, value=i) for i in range(1, 81)],
        limit=80,
        truncated=True,
    )
    text = render_result(result)
    assert "分组数超过上限" in text
    assert "表格过长，已省略" in text
    assert len(text) < 4500  # 总量受 RESULT_TEXT_LIMIT 约束


def test_render_empty_result_is_explicit() -> None:
    result = GroupResult(
        metric=MetricCode.ERROR_COUNT,
        dimension=DimensionCode.DAY,
        window=WINDOW,
        rows=[],
        limit=20,
    )
    text = render_result(result)
    assert "没有任何记录" in text
    assert "不要估算" in text


def test_render_day_truncation_mentions_recent_days() -> None:
    result = GroupResult(
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.DAY,
        window=WINDOW,
        rows=[GroupRow(name="2026-10-14", value=3)],
        limit=1,
        truncated=True,
    )
    text = render_result(result)
    assert "仅展示最近 1 个有数据的日期" in text


# ---- 过滤与排序（阶段 4）----


def _base_query(**overrides: Any) -> Any:
    """构造语句的最小公共入参（默认非时间维度 + 无过滤），便于逐个覆盖被测维度。"""
    params: dict[str, Any] = {
        "metric": MetricCode.TOTAL_TOKENS,
        "dimension": DimensionCode.MODEL,
        "start": WINDOW.start,
        "end": WINDOW.end,
        "scope_user_id": None,
        "limit": 5,
    }
    params.update(overrides)
    return build_group_query(**params)


def test_filters_are_anded_alongside_time_range_and_scope() -> None:
    """过滤只做额外 AND：时间区间与数据范围两条硬约束同时保留（不能被绕过）。"""
    scope = uuid4()
    applied = build_filters(model_code="deepseek", status=StatusFilter.FAILED)
    stmt = _base_query(scope_user_id=scope, filters=applied)
    sql = str(stmt)
    assert "ai_usage_record.create_time >=" in sql
    assert "ai_usage_record.create_time <" in sql
    assert "ai_usage_record.user_id =" in sql
    assert "ai_usage_record.model_code LIKE" in sql
    assert "ai_usage_record.status = " in sql


def test_status_filter_uses_exact_column_values() -> None:
    """状态只按 1 / 0 精确匹配（不把未知状态归到任何一边，口径不漂移）。"""
    def _status_params(stmt: Any) -> list[Any]:
        return [v for k, v in stmt.compile().params.items() if k.startswith("status")]

    failed = _base_query(filters=build_filters(status=StatusFilter.FAILED))
    assert _status_params(failed) == [0]
    assert str(failed) == str(_base_query(filters=build_filters(status="failed")))
    assert _status_params(_base_query(filters=build_filters(status=StatusFilter.SUCCESS))) == [1]


def test_name_filters_escape_like_wildcards() -> None:
    """`%` / `_` 必须按字面量匹配：否则模型给的过滤值会被当成通配符，条件被悄悄放大。"""
    applied = build_filters(agent_name="客服_助手%\\")
    stmt = _base_query(filters=applied)
    sql = str(stmt)
    assert "ai_usage_record.agent_name LIKE" in sql
    assert "ESCAPE '/'" in sql
    values = [value for value in stmt.compile().params.values() if isinstance(value, str)]
    # `_` / `%` 前置转义符，反斜杠按字面量保留（ESCAPE 指定后 `\` 不再是转义符）
    assert "客服/_助手/%\\" in values


def test_organization_filter_uses_subquery_and_keeps_group_join_unchanged() -> None:
    """组织过滤走子查询：分组语句的 join 结构由维度决定，过滤不改变它。"""
    applied = build_filters(organization_name="研发")
    by_model = str(_base_query(filters=applied))
    assert "IN (SELECT sys_organization.id" in by_model
    assert "LEFT OUTER JOIN" not in by_model

    by_org = str(_base_query(dimension=DimensionCode.ORGANIZATION, filters=applied))
    assert "LEFT OUTER JOIN sys_organization" in by_org
    assert "IN (SELECT sys_organization.id" in by_org


def test_no_filters_keeps_statement_identical_to_before() -> None:
    """不传过滤 / 传空过滤都不能改变语句（既有行为逐字保留）。"""
    plain = str(_base_query())
    empty = str(_base_query(filters=build_filters()))
    assert plain == empty


def test_sort_direction_decides_top_n_or_bottom_n() -> None:
    """排序方向决定取哪 N 组（Top-N / Bottom-N），默认与改造前一致（desc）。"""
    desc_sql = str(_base_query(sort=SortOrder.DESC))
    assert "metric_total_tokens DESC" in desc_sql
    assert str(_base_query()) == desc_sql  # 默认方向不变

    asc_sql = str(_base_query(sort=SortOrder.ASC))
    assert "metric_total_tokens ASC" in asc_sql


def test_day_dimension_ignores_sort_direction() -> None:
    """时间维度固定「按时间倒序取最近 N 个」：若跟随 sort 就变成「最早的 N 天」，语义相反。"""
    for sort in (SortOrder.ASC, SortOrder.DESC):
        order = str(_base_query(dimension=DimensionCode.DAY, sort=sort)).split("ORDER BY")[-1]
        assert "ai_usage_record.usage_date DESC" in order
        assert "metric_total_tokens" not in order


async def test_run_group_query_carries_filter_labels_and_effective_sort() -> None:
    session = RecordingSession(rows=[("deepseek", 10)])
    applied = build_filters(username="张三")
    result = await run_group_query(
        session,
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.PROVIDER,
        window=WINDOW,
        scope_user_id=None,
        limit=5,
        filters=applied,
        sort=SortOrder.ASC,
    )
    assert result.filters == ["用户 包含「张三」"]
    assert result.sort is SortOrder.ASC
    assert "ai_usage_record.provider_id" in str(session.statements[0])
    assert "ai_usage_record.username LIKE" in str(session.statements[0])

    day = await run_group_query(
        session,
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.DAY,
        window=WINDOW,
        scope_user_id=None,
        limit=5,
        sort=SortOrder.DESC,
    )
    # 时间维度的「生效方向」恒为 asc（展示顺序），与传入方向无关
    assert day.sort is SortOrder.ASC
    assert day.filters == []


def test_render_lists_filters_and_sort_direction() -> None:
    result = GroupResult(
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.ORGANIZATION,
        window=WINDOW,
        rows=[GroupRow(name="研发", value=10)],
        limit=20,
        filters=["组织 包含「研发」"],
        sort=SortOrder.ASC,
    )
    text = render_result(result)
    assert "- 过滤：组织 包含「研发」" in text
    assert "- 排序：按Token 总量升序" in text

    without_filters = GroupResult(
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.ORGANIZATION,
        window=WINDOW,
        rows=[GroupRow(name="研发", value=10)],
        limit=20,
    )
    plain = render_result(without_filters)
    assert "- 过滤" not in plain  # 无过滤时不加噪音行
    assert "- 排序：按Token 总量降序" in plain


def test_truncation_warning_is_direction_aware() -> None:
    common: dict[str, Any] = {
        "metric": MetricCode.AI_CALLS,
        "dimension": DimensionCode.AGENT,
        "window": WINDOW,
        "rows": [GroupRow(name="A", value=1)],
        "limit": 1,
        "truncated": True,
    }
    assert "最高的 1 组" in render_result(GroupResult(**common, sort=SortOrder.DESC))
    assert "最低的 1 组" in render_result(GroupResult(**common, sort=SortOrder.ASC))


def test_render_empty_result_with_filters_suggests_widening() -> None:
    filtered = GroupResult(
        metric=MetricCode.ERROR_COUNT,
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        rows=[],
        limit=20,
        filters=["状态 = 失败"],
    )
    text = render_result(filtered)
    assert "没有任何记录" in text
    assert "过滤条件可能过窄" in text

    unfiltered = GroupResult(
        metric=MetricCode.ERROR_COUNT,
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        rows=[],
        limit=20,
    )
    assert "过滤条件可能过窄" not in render_result(unfiltered)
