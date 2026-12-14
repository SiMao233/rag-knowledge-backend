"""Guard 的 Run 边界、完整 Turn 校验与中间件行为。"""

from types import SimpleNamespace

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.modules.ai.chat.context import (
    ContextBudgetMiddleware,
    ContextOverflowReason,
    ContextPolicy,
    WindowSource,
    check_model_request,
    final_summary_usage,
    starts_with_summary_turn,
)
from app.modules.ai.summary_context import SUMMARY_HISTORY_MARKER


def _policy(**overrides) -> ContextPolicy:
    values = {
        "budget_enabled": True,
        "context_window": 200,
        "window_source": WindowSource.MODEL,
        "window_reason": "test",
        "max_output_tokens": 0,
        "raw_max_output_tokens": 0,
        "reserve_tokens": 0,
        "tool_schema_reserve_tokens": 0,
        "available_input_tokens": 200,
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


def _request(messages, *, start=None, system="sys", tools=()):
    state = {"messages": list(messages)}
    if start is not None:
        state["context_run_start"] = start
    return ModelRequest(
        model=None,
        messages=list(messages),
        system_message=SystemMessage(content=system) if system else None,
        tools=list(tools),
        state=state,
    )


def _history_turn(prefix: str) -> list:
    return [HumanMessage(content=prefix * 100), AIMessage(content=prefix * 100)]


def test_under_limit_keeps_all_messages() -> None:
    messages = [*_history_turn("h"), HumanMessage(content="current")]
    request = _request(messages, start=2)
    budget = check_model_request(request, _policy(context_window=1000))

    assert budget.overflow_reason is None
    assert budget.messages == messages
    assert budget.trimmed_messages == 0


def test_oldest_complete_turn_is_trimmed() -> None:
    messages = [
        *_history_turn("a"),
        *_history_turn("b"),
        HumanMessage(content="current"),
    ]
    request = _request(messages, start=4)
    budget = check_model_request(request, _policy(context_window=120))

    assert budget.overflow_reason is None
    assert budget.trimmed_turns == 1
    assert budget.trimmed_messages == 2
    assert budget.messages == [*_history_turn("b"), HumanMessage(content="current")]


def test_active_tool_chain_is_never_trimmed() -> None:
    prefix = _history_turn("h")
    active = [
        HumanMessage(content="question"),
        AIMessage(
            content="",
            tool_calls=[{"name": "echo", "args": {}, "id": "call-1"}],
        ),
        ToolMessage(content="result", tool_call_id="call-1"),
        AIMessage(content="final"),
    ]
    messages = [*prefix, *active]
    request = _request(messages, start=2)
    budget = check_model_request(request, _policy(context_window=80))

    assert budget.overflow_reason is None
    assert budget.messages == active
    assert budget.trimmed_turns == 1


def test_active_turn_over_limit_is_blocked() -> None:
    messages = [HumanMessage(content="x" * 1000), AIMessage(content="y" * 1000)]
    request = _request(messages, start=0)
    budget = check_model_request(request, _policy(context_window=100))

    assert budget.overflow_reason is ContextOverflowReason.ACTIVE_TURN
    assert budget.messages == messages


def test_incomplete_prefix_turn_is_not_trimmed() -> None:
    messages = [
        HumanMessage(content="q" * 100),
        ToolMessage(content="orphan-tool", tool_call_id="missing"),
        HumanMessage(content="current"),
    ]
    request = _request(messages, start=2)
    budget = check_model_request(request, _policy(context_window=50))

    assert budget.overflow_reason is ContextOverflowReason.ACTIVE_TURN
    assert budget.trimmed_messages == 0


def test_orphan_tool_before_first_user_is_not_trimmed() -> None:
    messages = [
        ToolMessage(content="orphan", tool_call_id="missing"),
        HumanMessage(content="current"),
    ]
    request = _request(messages, start=1)
    budget = check_model_request(request, _policy(context_window=45))

    assert budget.overflow_reason is ContextOverflowReason.ACTIVE_TURN
    assert budget.trimmed_messages == 0


def test_complete_tool_turn_in_prefix_is_trimmable() -> None:
    messages = [
        HumanMessage(content="q" * 100),
        AIMessage(
            content="",
            tool_calls=[{"name": "echo", "args": {}, "id": "call-1"}],
        ),
        ToolMessage(content="result", tool_call_id="call-1"),
        AIMessage(content="final"),
        HumanMessage(content="current"),
    ]
    request = _request(messages, start=4)
    budget = check_model_request(request, _policy(context_window=80))

    assert budget.overflow_reason is None
    assert budget.messages == [HumanMessage(content="current")]
    assert budget.trimmed_turns == 1


def test_missing_boundary_does_not_trim() -> None:
    messages = [*_history_turn("h"), HumanMessage(content="current")]
    request = _request(messages)
    budget = check_model_request(request, _policy(context_window=50))

    assert budget.overflow_reason is ContextOverflowReason.ACTIVE_TURN
    assert budget.messages == messages


def test_budget_disabled_still_blocks_without_trimming() -> None:
    messages = [*_history_turn("h"), HumanMessage(content="current")]
    request = _request(messages, start=2)
    budget = check_model_request(
        request,
        _policy(context_window=50, budget_enabled=False),
    )

    assert budget.overflow_reason is ContextOverflowReason.ACTIVE_TURN
    assert budget.messages == messages
    assert budget.trimmed_messages == 0


def test_system_overflow_reason() -> None:
    request = _request([HumanMessage(content="q")], start=1, system="x" * 1000)
    budget = check_model_request(request, _policy(context_window=50))

    assert budget.overflow_reason is ContextOverflowReason.SYSTEM


def test_guard_counts_actual_tool_schema() -> None:
    request = _request(
        [HumanMessage(content="q")],
        start=1,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "huge",
                    "description": "d" * 1000,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    budget = check_model_request(request, _policy(context_window=1000))

    assert budget.tool_schema_tokens > 0


def test_before_agent_captures_run_boundary() -> None:
    guard = ContextBudgetMiddleware(_policy())

    assert guard.before_agent({"messages": [1, 2, 3]}, None) == {
        "context_run_start": 3
    }


@pytest.mark.asyncio
async def test_middleware_sync_and_async_handler() -> None:
    guard = ContextBudgetMiddleware(_policy(context_window=1000))
    request = _request([HumanMessage(content="q")], start=1)
    seen = []

    assert guard.wrap_model_call(request, lambda req: seen.append(req) or "sync") == "sync"
    async def handler(req):
        seen.append(req)
        return "async"

    assert await guard.awrap_model_call(request, handler) == "async"
    assert len(seen) == 2


class _RecordingGuard(ContextBudgetMiddleware):
    def __init__(self, policy, *, history_message_count=None):
        super().__init__(policy, history_message_count=history_message_count)
        self.calls = []

    def _prepare(self, request):
        self.calls.append(
            (request.state.get("context_run_start"), len(request.messages))
        )
        return super()._prepare(request)


class _FakeWithTools(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def bind(self, **kwargs):
        return self


@tool
def _echo(x: str) -> str:
    """Echo."""
    return x


@pytest.mark.asyncio
async def test_guard_runs_on_initial_and_post_tool_model_calls() -> None:
    guard = _RecordingGuard(_policy(context_window=100000), history_message_count=2)
    model = _FakeWithTools(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "_echo", "args": {"x": "hi"}, "id": "call-1"}
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(
        model,
        [_echo],
        system_prompt="SYS",
        middleware=[guard],
    )
    await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content="old"),
                AIMessage(content="old answer"),
                HumanMessage(content="new"),
            ]
        }
    )

    assert guard.calls == [(2, 3), (2, 5)]


@pytest.mark.asyncio
async def test_guard_records_each_model_request_for_audit() -> None:
    records = []
    guard = ContextBudgetMiddleware(
        _policy(context_window=100000), records=records, history_message_count=2
    )
    model = _FakeWithTools(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "_echo", "args": {"x": "hi"}, "id": "call-1"}
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(model, [_echo], system_prompt="SYS", middleware=[guard])

    await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content="old"),
                AIMessage(content="old answer"),
                HumanMessage(content="new"),
            ]
        }
    )

    assert len(records) == 2
    assert records[0].run_start_index == 2
    assert records[0].active_turn_messages == 1
    assert records[1].run_start_index == 2
    assert records[1].active_turn_messages == 3


def test_current_complete_turn_is_not_trimmed_with_explicit_history_boundary() -> None:
    messages = [
        *_history_turn("h"),
        HumanMessage(content="current" * 100),
        AIMessage(content="answer" * 100),
    ]
    request = _request(messages, start=2)
    budget = check_model_request(request, _policy(context_window=50))

    assert budget.overflow_reason is ContextOverflowReason.ACTIVE_TURN
    assert budget.messages == messages[2:]


# ---- 阶段 5.5：摘要 Turn 裁剪与实际使用判定 ----


def test_summary_turn_is_trimmed_first() -> None:
    messages = [
        HumanMessage(content=SUMMARY_HISTORY_MARKER),
        AIMessage(content="summary"),
        *_history_turn("b"),
        HumanMessage(content="current"),
    ]
    request = _request(messages, start=4)
    budget = check_model_request(request, _policy(context_window=120))

    assert budget.overflow_reason is None
    assert budget.trimmed_turns == 1
    assert not starts_with_summary_turn(budget.messages)
    assert budget.messages[0].content == "b" * 100


def test_starts_with_summary_turn_only_checks_first_message() -> None:
    marker = HumanMessage(content=SUMMARY_HISTORY_MARKER)

    assert starts_with_summary_turn([marker])
    assert not starts_with_summary_turn(
        [HumanMessage(content="question"), marker]
    )
    assert not starts_with_summary_turn([])


def test_final_summary_usage_matrix() -> None:
    marker = HumanMessage(content=SUMMARY_HISTORY_MARKER)
    raw = HumanMessage(content="question")
    overflow = ContextOverflowReason.INPUT

    def record(messages, reason=None):
        return SimpleNamespace(overflow_reason=reason, messages=messages)

    assert final_summary_usage(False, [record([marker])]) == (False, False)
    assert final_summary_usage(True, [record([marker])]) == (True, False)
    assert final_summary_usage(True, [record([raw])]) == (False, True)
    assert final_summary_usage(
        True, [record([marker], reason=overflow)]
    ) == (False, False)
    assert final_summary_usage(
        True, [record([marker]), record([raw])]
    ) == (False, True)
    assert final_summary_usage(
        True, [record([marker]), record([marker], reason=overflow)]
    ) == (True, False)
