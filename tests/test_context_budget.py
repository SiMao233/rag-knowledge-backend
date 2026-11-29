"""初始上下文预算分配与 ContextStats 口径。"""

from app.modules.ai.chat.context import (
    ContextOverflowReason,
    ContextPolicy,
    WindowSource,
    plan_context,
)
from app.modules.ai.chat.context.estimator import (
    MESSAGE_OVERHEAD_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    HeuristicTokenCounter,
    default_token_counter,
)
from app.modules.ai.chat.messages import compose_system_prompt


def _policy(**overrides) -> ContextPolicy:
    values = {
        "budget_enabled": True,
        "context_window": 20000,
        "window_source": WindowSource.MODEL,
        "window_reason": "test",
        "max_output_tokens": 0,
        "raw_max_output_tokens": 0,
        "reserve_tokens": 0,
        "tool_schema_reserve_tokens": 0,
        "available_input_tokens": 20000,
        "history_turns": 10,
        "rag_max_tokens": 4000,
        "max_message_chars": 2000,
        "tool_max_calls": 8,
        "tool_result_max_tokens": 12000,
        "tool_result_reserve_tokens": 0,
        "max_tool_output_chars": 3000,
        "tools_enabled": False,
    }
    values.update(overrides)
    return ContextPolicy(**values)


def _run(policy: ContextPolicy, *, history=None, hits=None, context_as_message=True, tools=()):
    return plan_context(
        policy=policy,
        system_prompt="sys",
        user_input="question",
        history=history or [],
        hits=hits or [],
        tools=tools,
        context_as_message=context_as_message,
    )


def test_stats_sum_matches_estimated_input() -> None:
    result = _run(
        _policy(),
        history=[("user", "u" * 100), ("assistant", "a" * 100)],
        hits=[{"content": "r" * 100, "document_name": "doc"}],
    )
    stats = result.stats

    assert stats.estimated_input_tokens == (
        stats.system_prompt_tokens
        + stats.rag_tokens
        + stats.user_input_tokens
        + stats.history_tokens
        + stats.tool_schema_tokens
        + stats.protocol_overhead_tokens
    )
    assert stats.protocol_overhead_tokens == REQUEST_OVERHEAD_TOKENS
    assert stats.tool_result_reserve_tokens == 0


def test_rag_mode_and_tool_mode_do_not_double_count_system_rag() -> None:
    hits = [{"content": "r" * 100, "document_name": "doc"}]
    rag_mode = _run(_policy(), hits=hits, context_as_message=True)
    tool_mode = _run(_policy(), hits=hits, context_as_message=False)
    counter = default_token_counter()

    rag_block = compose_system_prompt("", rag_mode.context)
    assert rag_mode.stats.rag_tokens == (
        counter.count_text(rag_block) + MESSAGE_OVERHEAD_TOKENS
    )
    final_system = compose_system_prompt("sys", tool_mode.context)
    assert tool_mode.stats.system_prompt_tokens == (
        counter.count_text("sys") + MESSAGE_OVERHEAD_TOKENS
    )
    assert tool_mode.stats.rag_tokens == (
        counter.count_text(final_system) - counter.count_text("sys")
    )


def test_tool_reserve_is_subtracted_before_rag_and_history() -> None:
    policy = _policy(tools_enabled=True, tool_result_reserve_tokens=5966)
    result = _run(
        policy,
        history=[("user", "u" * 1000), ("assistant", "a" * 1000)],
        hits=[{"content": "r" * 1000, "document_name": "doc"}],
    )

    dynamic = 20000 - (
        result.stats.system_prompt_tokens
        + result.stats.user_input_tokens
        + result.stats.tool_schema_tokens
        + result.stats.protocol_overhead_tokens
    )
    assert result.stats.tool_result_reserve_tokens == min(5966, dynamic // 3)
    assert result.stats.estimated_input_tokens <= 20000


def test_rag_unused_budget_goes_to_history() -> None:
    history = []
    for index in range(20):
        history.extend(
            [
                ("user", f"u{index}" * 1000),
                ("assistant", f"a{index}" * 1000),
            ]
        )
    small_rag = _run(
        _policy(history_turns=20),
        history=history,
        hits=[{"content": "r" * 100, "document_name": "doc"}],
    )
    large_rag = _run(
        _policy(history_turns=20),
        history=history,
        hits=[{"content": "知" * 4000, "document_name": "doc"}],
    )

    assert small_rag.stats.history_turns > large_rag.stats.history_turns
    assert small_rag.stats.estimated_input_tokens <= 20000
    assert large_rag.stats.estimated_input_tokens <= 20000


def test_history_floor_is_kept_when_rag_is_large() -> None:
    policy = _policy(context_window=4000, rag_max_tokens=4000)
    result = _run(
        policy,
        history=[("user", "u" * 1000), ("assistant", "a" * 1000)],
        hits=[{"content": "r" * 4000, "document_name": "doc"}],
    )

    assert result.stats.history_turns == 1
    assert result.stats.history_tokens > 0
    assert result.stats.estimated_input_tokens <= 4000


def test_zero_history_turns_does_not_reserve_history_budget_for_rag() -> None:
    history = [("user", "u" * 1000), ("assistant", "a" * 1000)]
    hits = [{"content": "r" * 15000, "document_name": "doc"}]
    policy = _policy(context_window=4000, rag_max_tokens=4000, history_turns=0)

    with_history = _run(policy, history=history, hits=hits)
    without_history = _run(policy, history=[], hits=hits)

    assert with_history.stats.history_turns == 0
    assert with_history.stats.rag_tokens == without_history.stats.rag_tokens
    assert len(with_history.hits) == len(without_history.hits)


def test_history_and_rag_fit_within_limit() -> None:
    policy = _policy(context_window=10000, rag_max_tokens=4000)
    result = _run(
        policy,
        history=[("user", "u" * 3000), ("assistant", "a" * 3000)],
        hits=[{"content": "r" * 4000, "document_name": "doc"}],
    )

    assert result.overflow_reason is None
    assert result.stats.estimated_input_tokens <= 10000
    assert result.stats.rag_tokens > 0
    assert result.stats.history_tokens > 0


class _FinalSystemOvercountingCounter(HeuristicTokenCounter):
    """模拟最终 system 组装比 RAG context 估算更贵，触发“先减 RAG”分支。"""

    def count_text(self, text: str) -> int:
        total = super().count_text(text)
        if "sys" in text and "\n\n" in text:
            return total + 100000
        return total


def test_final_over_budget_drops_rag_first() -> None:
    result = plan_context(
        policy=_policy(),
        system_prompt="sys",
        user_input="question",
        history=[("user", "u"), ("assistant", "a")],
        hits=[{"content": "r" * 100, "document_name": "doc"}],
        context_as_message=False,
        counter=_FinalSystemOvercountingCounter(),
    )

    assert result.overflow_reason is None
    assert result.hits == []
    assert result.stats.rag_tokens == 0


def test_tool_schema_actual_value_can_exceed_reserve() -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "large",
            "description": "d" * 2000,
            "parameters": {"type": "object", "properties": {}},
        },
    }
    result = _run(
        _policy(tools_enabled=True, tool_schema_reserve_tokens=10),
        tools=[tool],
    )

    assert result.stats.tool_schema_tokens > 10


def test_budget_disabled_keeps_full_rag_but_applies_history_limits() -> None:
    policy = _policy(budget_enabled=False, context_window=10)
    result = _run(
        policy,
        history=[
            ("user", "u1"),
            ("assistant", "a1"),
            ("user", "u2"),
            ("assistant", "a2"),
        ],
        hits=[{"content": "r" * 100, "document_name": "doc"}],
    )

    assert result.stats.budget_enabled is False
    assert result.overflow_reason is None
    assert result.stats.history_turns == 2
    assert len(result.history) == 4
    assert result.context
    assert result.stats.over_by_tokens > 0


def test_budget_disabled_still_returns_config_overflow() -> None:
    policy = _policy(budget_enabled=False, config_valid=False)
    result = _run(policy)

    assert result.overflow_reason is ContextOverflowReason.CONFIG
    assert result.history == []
    assert result.hits == []


def test_budget_enabled_normal_plan() -> None:
    policy = _policy()
    result = plan_context(
        policy=policy,
        system_prompt="sys",
        user_input="question",
        history=[("user", "u"), ("assistant", "a")],
        hits=[{"content": "r", "document_name": "doc"}],
        context_as_message=True,
    )

    assert result.stats.budget_enabled is True
    assert result.history
    assert result.context


def test_system_and_user_overflow_reasons() -> None:
    system = _run(
        _policy(context_window=5),
        history=[],
    )
    user = _run(
        _policy(context_window=40),
        history=[],
        hits=[],
    )

    assert system.overflow_reason is ContextOverflowReason.SYSTEM
    assert user.overflow_reason is ContextOverflowReason.INPUT
