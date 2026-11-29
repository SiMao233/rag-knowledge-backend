"""工具预算并发、截断与中间件组合测试。"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallRequest, ToolErrorMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.modules.ai.chat.context.estimator import default_token_counter
from app.modules.ai.tooling.runtime import (
    ToolBudgetCounter,
    ToolCallCountMiddleware,
    ToolOutputBudgetMiddleware,
    build_tool_budget_middleware,
)


def _request(call_id: str = "c1", name: str = "echo") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": call_id},
        tool=None,
        state={},
        runtime=None,
    )


def _tool_result(content: str, call_id: str = "c1") -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=call_id,
        artifact={"keep": "me"},
        metadata={"keep": "me"},
    )


def test_tool_budget_counter_commits_exact_text() -> None:
    counter = ToolBudgetCounter(10, default_token_counter().count_text)
    result = counter.commit("abcd")

    assert result.text == "abcd"
    assert result.tokens == 1
    assert result.truncated is False
    assert counter.used_tokens == 1


def test_tool_budget_counter_truncates_and_never_exceeds_limit() -> None:
    counter = ToolBudgetCounter(10, default_token_counter().count_text)
    result = counter.commit("x" * 1000)

    assert result.truncated is True
    assert result.tokens <= 10
    assert counter.used_tokens == result.tokens
    assert counter.used_tokens <= counter.max_result_tokens
    assert default_token_counter().count_text(result.text) <= 10


def test_tool_budget_counter_zero_budget_is_empty() -> None:
    counter = ToolBudgetCounter(0, default_token_counter().count_text)
    result = counter.commit("x")

    assert result.text == ""
    assert result.tokens == 0
    assert result.truncated is True
    assert counter.used_tokens == 0


def test_tool_budget_counter_parallel_commits_stay_under_limit() -> None:
    counter = ToolBudgetCounter(30, default_token_counter().count_text)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(counter.commit, ["x" * 100] * 20))

    assert sum(result.tokens for result in results) <= 30
    assert counter.used_tokens <= 30
    assert all(result.tokens == default_token_counter().count_text(result.text) for result in results)


def test_tool_output_middleware_preserves_artifact_and_truncates() -> None:
    counter = ToolBudgetCounter(1000, default_token_counter().count_text)
    middleware = ToolOutputBudgetMiddleware(10, counter)
    result = middleware.wrap_tool_call(
        _request(),
        lambda _request: _tool_result("x" * 100),
    )

    assert isinstance(result, ToolMessage)
    assert len(result.content) <= 10
    assert result.tool_call_id == "c1"
    assert result.artifact == {"keep": "me"}
    assert result.metadata == {"keep": "me"}


@pytest.mark.asyncio
async def test_tool_output_middleware_async_and_cumulative_limit() -> None:
    counter = ToolBudgetCounter(2, default_token_counter().count_text)
    middleware = ToolOutputBudgetMiddleware(1000, counter)

    async def call(request):
        return _tool_result("abcd", request.tool_call["id"])

    first = await middleware.awrap_tool_call(_request("c1"), call)
    second = await middleware.awrap_tool_call(_request("c2"), call)

    assert isinstance(first, ToolMessage)
    assert isinstance(second, ToolMessage)
    assert counter.used_tokens <= 2
    assert second.tool_call_id == "c2"


def test_tool_output_middleware_leaves_non_string_content() -> None:
    counter = ToolBudgetCounter(1000, default_token_counter().count_text)
    middleware = ToolOutputBudgetMiddleware(10, counter)
    result = ToolMessage(
        content=[{"type": "text", "text": "x" * 100}],
        tool_call_id="c1",
    )

    assert middleware._limit(result) is result


def test_tool_call_count_middleware_blocks_after_limit() -> None:
    middleware = ToolCallCountMiddleware(global_limit=1)

    def handler(request):
        return _tool_result("ok", request.tool_call["id"])

    first = middleware.wrap_tool_call(_request("c1"), handler)
    second = middleware.wrap_tool_call(_request("c2"), handler)

    assert first.content == "ok"
    assert second.status == "error"
    assert second.tool_call_id == "c2"


def test_tool_call_count_middleware_parallel_limit() -> None:
    middleware = ToolCallCountMiddleware(global_limit=2)

    def call(index: int) -> bool:
        return middleware._reserve("echo")

    with ThreadPoolExecutor(max_workers=8) as pool:
        allowed = list(pool.map(call, range(20)))

    assert sum(allowed) == 2


def test_build_tool_budget_middleware_order() -> None:
    middleware = build_tool_budget_middleware(
        max_output_chars=10,
        max_result_tokens=100,
        max_tool_calls=2,
        count_text=default_token_counter().count_text,
    )

    assert [type(item).__name__ for item in middleware] == [
        "ToolOutputBudgetMiddleware",
        "ToolCallCountMiddleware",
    ]


class _RecordingOutput(ToolOutputBudgetMiddleware):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = []

    def _limit(self, result):
        if isinstance(result, ToolMessage):
            self.seen.append(result.tool_call_id)
        return super()._limit(result)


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
async def test_limit_messages_go_through_output_budget() -> None:
    output = _RecordingOutput(
        1000, ToolBudgetCounter(1000, default_token_counter().count_text)
    )
    count = ToolCallCountMiddleware(global_limit=1)
    model = _FakeWithTools(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "_echo", "args": {"x": "a"}, "id": "c1"},
                    {"name": "_echo", "args": {"x": "b"}, "id": "c2"},
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(
        model,
        [_echo],
        system_prompt="SYS",
        middleware=[output, count],
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

    assert set(output.seen) == {"c1", "c2"}
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert {message.tool_call_id for message in tool_messages} == {"c1", "c2"}


@pytest.mark.asyncio
async def test_tool_error_message_goes_through_output_budget() -> None:
    output = _RecordingOutput(
        1000, ToolBudgetCounter(1000, default_token_counter().count_text)
    )

    @tool
    def _boom(x: str) -> str:
        """Boom."""
        raise ValueError("secret")

    model = _FakeWithTools(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "_boom", "args": {"x": "a"}, "id": "c1"}],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(
        model,
        [_boom],
        system_prompt="SYS",
        middleware=[
            output,
            ToolErrorMiddleware(on_error=lambda exc, request: "SAFE ERROR"),
        ],
    )
    await agent.ainvoke({"messages": [HumanMessage(content="go")]})

    assert output.seen == ["c1"]
