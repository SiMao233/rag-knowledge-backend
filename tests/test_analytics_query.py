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
from sqlalchemy.dialects import mysql

from app.core.config import get_settings
from app.modules.ai.analytics import query as analytics_query
from app.modules.ai.analytics.query import (
    GroupResult,
    GroupRow,
    build_group_query,
    build_result_payload,
    clamp_limit,
    format_value,
    render_result,
    resolve_scope,
    run_group_query,
)
from app.modules.ai.analytics.registry import (
    AnalyticsError,
    ChartType,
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
        metrics=[MetricCode.TOTAL_TOKENS],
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
        metrics=[MetricCode.TOTAL_COST],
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
        metrics=[MetricCode.TOTAL_TOKENS],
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
        metrics=[MetricCode.AI_CALLS],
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
        metrics=[MetricCode.AI_CALLS],
        dimension=DimensionCode.AGENT,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=uuid4(),
        limit=5,
    )
    global_stmt = build_group_query(
        metrics=[MetricCode.AI_CALLS],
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
            metrics=[MetricCode.AI_CALLS],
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
        metrics=[MetricCode.AI_CALLS],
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
        metrics=[MetricCode.AI_CALLS],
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
        metrics=[MetricCode.TOTAL_TOKENS],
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
            metrics=[MetricCode.AI_CALLS],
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
        "metrics": [MetricCode.TOTAL_TOKENS],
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
        metrics=[MetricCode.TOTAL_TOKENS],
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
        metrics=[MetricCode.TOTAL_TOKENS],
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


# ---- 多指标与图形建议（阶段 5）----

# 改造前（阶段 4）单指标语句的**逐字**输出：bind 参数名由构造顺序决定，故可冻结。
# 一旦有人改动语句结构（多 JOIN、多 SELECT、别名、排序表达式、参数顺序），这里立刻报错。
FROZEN_SINGLE_METRIC_SQL = (
    "SELECT ai_usage_record.model_code AS group_name, "
    "coalesce(sum(ai_usage_record.total_tokens), :coalesce_1) AS metric_total_tokens \n"
    "FROM ai_usage_record \n"
    "WHERE ai_usage_record.create_time >= :create_time_1 AND "
    "ai_usage_record.create_time < :create_time_2 "
    "GROUP BY ai_usage_record.model_instance_id, ai_usage_record.model_code "
    "ORDER BY metric_total_tokens DESC\n LIMIT :param_1"
)
# 同一语句在**实际执行的 MySQL 方言**下的渲染（占位符风格不同，结构必须一致）
FROZEN_SINGLE_METRIC_SQL_MYSQL = (
    "SELECT ai_usage_record.model_code AS group_name, "
    "coalesce(sum(ai_usage_record.total_tokens), %s) AS metric_total_tokens \n"
    "FROM ai_usage_record \n"
    "WHERE ai_usage_record.create_time >= %s AND ai_usage_record.create_time < %s "
    "GROUP BY ai_usage_record.model_instance_id, ai_usage_record.model_code "
    "ORDER BY metric_total_tokens DESC \n LIMIT %s"
)
FROZEN_SINGLE_METRIC_DAY_SQL = (
    "SELECT ai_usage_record.usage_date AS group_name, count(*) AS metric_ai_calls \n"
    "FROM ai_usage_record \n"
    "WHERE ai_usage_record.create_time >= :create_time_1 AND "
    "ai_usage_record.create_time < :create_time_2 "
    "GROUP BY ai_usage_record.usage_date, ai_usage_record.usage_date "
    "ORDER BY ai_usage_record.usage_date DESC\n LIMIT :param_1"
)


def test_single_metric_sql_is_byte_identical_to_pre_multi_metric_output() -> None:
    """兼容性回归：统一指标列表后，单指标语句必须与阶段 4 **逐字一致**（不是「大致一样」）。"""
    plain = build_group_query(
        metrics=[MetricCode.TOTAL_TOKENS],
        dimension=DimensionCode.MODEL,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=20,
    )
    assert str(plain) == FROZEN_SINGLE_METRIC_SQL
    # 语句生成器（默认方言）与真正执行的 MySQL 方言都要逐字一致：
    # 前者防结构漂移，后者防「只在 MySQL 上变样」的方言差异被忽略
    assert str(plain.compile(dialect=mysql.dialect())) == FROZEN_SINGLE_METRIC_SQL_MYSQL

    day = build_group_query(
        metrics=[MetricCode.AI_CALLS],
        dimension=DimensionCode.DAY,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=20,
    )
    assert str(day) == FROZEN_SINGLE_METRIC_DAY_SQL


def test_multi_metric_query_selects_one_column_per_metric_and_orders_by_primary() -> None:
    stmt = build_group_query(
        metrics=[MetricCode.AI_CALLS, MetricCode.TOTAL_COST],
        dimension=DimensionCode.MODEL,
        start=WINDOW.start,
        end=WINDOW.end,
        scope_user_id=None,
        limit=5,
    )
    sql = str(stmt)
    assert "count(*) AS metric_ai_calls" in sql
    assert "sum(ai_usage_record.total_cost)" in sql
    assert "AS metric_total_cost" in sql
    # 排序用主指标（第一个），不按合计
    assert "ORDER BY metric_ai_calls DESC" in sql
    assert stmt._limit == 6


def test_empty_metric_list_is_rejected() -> None:
    with pytest.raises(AnalyticsError) as exc:
        build_group_query(
            metrics=[],
            dimension=DimensionCode.MODEL,
            start=WINDOW.start,
            end=WINDOW.end,
            scope_user_id=None,
            limit=5,
        )
    assert "至少需要一个指标" in str(exc.value)


def test_default_limit_depends_on_dimension(analytics_settings) -> None:
    """不传 limit 时：时间维度 31（覆盖近 30 天 / 自然月），其它维度仍是 20。"""
    analytics_settings.analytics_max_rows = 50
    assert clamp_limit(None) == analytics_query.DEFAULT_LIMIT  # 不传维度时保持旧行为
    assert clamp_limit(None, dimension=DimensionCode.MODEL) == 20
    assert clamp_limit(None, dimension=DimensionCode.DAY) == 31
    assert clamp_limit(5, dimension=DimensionCode.DAY) == 5  # 显式传值不受维度默认影响
    assert clamp_limit(999, dimension=DimensionCode.DAY) == 50
    # 总上限小于维度默认值时仍夹到上限（默认值不能突破 ANALYTICS_MAX_ROWS）
    analytics_settings.analytics_max_rows = 10
    assert clamp_limit(None, dimension=DimensionCode.DAY) == 10


async def test_day_dimension_default_limit_reaches_latest_n_before_reversing(
    analytics_settings,
) -> None:
    """时间维度不传 limit 时取最近 31 个日期（语句层 `limit + 1` 多取一行判截断）。"""
    analytics_settings.analytics_max_rows = 50
    session = RecordingSession(rows=[("2026-10-14", 3)])
    result = await run_group_query(
        session,
        metrics=[MetricCode.AI_CALLS],
        dimension=DimensionCode.DAY,
        window=WINDOW,
        scope_user_id=None,
    )
    assert result.limit == 31
    assert session.statements[0]._limit == 32
    assert "ai_usage_record.usage_date DESC" in str(session.statements[0])


async def test_multi_metric_rows_carry_every_metric_value() -> None:
    """多指标结果：`values` 含全部指标（金额保字符串精度），`value` = 主指标值。"""
    session = RecordingSession(rows=[("deepseek-v4-flash", 7, Decimal("12.345600"))])
    result = await run_group_query(
        session,
        metrics=[MetricCode.AI_CALLS, MetricCode.TOTAL_COST],
        dimension=DimensionCode.MODEL,
        window=WINDOW,
        scope_user_id=None,
        limit=5,
    )
    assert result.metrics == [MetricCode.AI_CALLS, MetricCode.TOTAL_COST]
    assert result.extra_metrics == [MetricCode.TOTAL_COST]
    row = result.rows[0]
    assert row.value == 7
    assert row.values == {"ai_calls": 7, "total_cost": "12.345600"}

    assert session.statements[0]._limit == 6


def test_render_multi_metric_table_lists_every_metric() -> None:
    result = GroupResult(
        metric=MetricCode.TOTAL_TOKENS,
        extra_metrics=[MetricCode.INPUT_TOKENS],
        dimension=DimensionCode.DAY,
        window=WINDOW,
        rows=[
            GroupRow(
                name="2026-10-14",
                value=300,
                values={"total_tokens": 300, "input_tokens": 120},
            )
        ],
        limit=31,
    )
    text = render_result(result)
    assert "| 日期 | Token 总量（token） | 输入 Token（token） |" in text
    assert "| 2026-10-14 | 300 | 120 |" in text
    assert "- 指标：Token 总量（total_tokens，单位：token）、输入 Token（input_tokens，单位：token）" in text
    # 排序文案仍按主指标口径（时间维度固定正序）
    assert "- 排序：按日期正序" in text


def test_table_payload_is_unchanged_and_has_no_chart_or_data_type() -> None:
    """单指标载荷逐字不变：没有 `chart` 键（不是 null），`dimension` 也没有 `dataType`。"""
    result = GroupResult(
        metric=MetricCode.TOTAL_TOKENS,
        dimension=DimensionCode.MODEL,
        window=WINDOW,
        rows=[GroupRow(name="deepseek-v4-flash", value=1234567)],
        limit=20,
    )
    payload = build_result_payload(result)
    assert payload["kind"] == "table"
    assert "chart" not in payload
    assert payload["dimension"] == {"code": "model", "label": "模型"}
    assert payload["columns"] == [
        {"key": "name", "label": "模型"},
        {"key": "value", "label": "Token 总量（token）", "unit": "token"},
    ]
    assert payload["rows"] == [{"name": "deepseek-v4-flash", "value": 1234567}]
    assert payload["query"]["orderBy"] == {"field": "value", "direction": "desc"}


def test_series_payload_shape() -> None:
    result = GroupResult(
        metric=MetricCode.TOTAL_TOKENS,
        extra_metrics=[MetricCode.INPUT_TOKENS, MetricCode.TOTAL_COST],
        dimension=DimensionCode.DAY,
        window=WINDOW,
        rows=[
            GroupRow(
                name="2026-10-14",
                value=300,
                values={
                    "total_tokens": 300,
                    "input_tokens": 120,
                    "total_cost": "12.345600",
                },
            )
        ],
        limit=31,
        truncated=True,
    )
    payload = build_result_payload(result)

    assert payload["kind"] == "series"
    assert "chart" not in payload
    assert payload["dimension"] == {"code": "day", "label": "日期", "dataType": "date"}
    assert payload["metric"]["code"] == "total_tokens"  # 主指标
    assert [column["key"] for column in payload["columns"]] == [
        "total_tokens",
        "input_tokens",
        "total_cost",
    ]
    assert payload["columns"][2] == {
        "key": "total_cost",
        "label": "调用成本（元）",
        "unit": "元",
        "valueType": "decimal",
        "precision": 2,
    }
    assert payload["rows"] == [
        {
            "name": "2026-10-14",
            "values": {"total_tokens": 300, "input_tokens": 120, "total_cost": "12.345600"},
        }
    ]
    assert payload["rowCount"] == 1
    assert payload["truncated"] is True
    assert payload["limit"] == 31
    # 时间维度：field 仍是分类轴名（多指标不改变时间维度的排序语义）
    assert payload["query"]["orderBy"] == {"field": "name", "direction": "asc"}


def test_series_payload_category_axis_and_primary_metric_order() -> None:
    result = GroupResult(
        metric=MetricCode.AI_CALLS,
        extra_metrics=[MetricCode.ERROR_COUNT],
        dimension=DimensionCode.MODEL,
        window=WINDOW,
        rows=[GroupRow(name="qwen3-max", value=9, values={"ai_calls": 9, "error_count": 2})],
        limit=20,
        sort=SortOrder.ASC,
    )
    payload = build_result_payload(result)
    assert payload["dimension"]["dataType"] == "category"
    # `orderBy.field` 与 columns[].key 同命名空间：多指标时 = 主指标码
    assert payload["query"]["orderBy"] == {"field": "ai_calls", "direction": "asc"}
    assert payload["columns"][0]["key"] == "ai_calls"


def test_chart_key_only_appears_when_suggested() -> None:
    table = GroupResult(
        metric=MetricCode.AI_CALLS,
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        rows=[GroupRow(name="客服助手", value=3)],
        limit=20,
    )
    series = GroupResult(
        metric=MetricCode.AI_CALLS,
        extra_metrics=[MetricCode.ERROR_COUNT],
        dimension=DimensionCode.AGENT,
        window=WINDOW,
        rows=[GroupRow(name="客服助手", value=3, values={"ai_calls": 3, "error_count": 1})],
        limit=20,
    )

    assert build_result_payload(table, ChartType.PIE)["chart"] == {"type": "pie"}
    assert build_result_payload(series, ChartType.LINE)["chart"] == {"type": "line"}
    assert "chart" not in build_result_payload(table)
    assert "chart" not in build_result_payload(series)
