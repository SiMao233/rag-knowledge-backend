"""Context 基础估算测试：不依赖数据库、模型或网络。"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.modules.ai.chat.context.estimator import (
    MESSAGE_OVERHEAD_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    HeuristicTokenCounter,
)


def test_count_text_handles_empty_ascii_and_cjk() -> None:
    counter = HeuristicTokenCounter()

    assert counter.count_text("") == 0
    assert counter.count_text("abcd") == 1
    assert counter.count_text("abcde") == 2
    assert counter.count_text("你好") == 2
    assert counter.count_text("你好abcd") == 3


def test_count_message_adds_message_overhead() -> None:
    counter = HeuristicTokenCounter()
    message = HumanMessage(content="hi")

    assert counter.count_message(message) == counter.count_text("hi") + MESSAGE_OVERHEAD_TOKENS


def test_tool_message_ignores_artifact_metadata_and_name() -> None:
    counter = HeuristicTokenCounter()
    plain = ToolMessage(content="abc", tool_call_id="id")
    decorated = ToolMessage(
        content="abc",
        tool_call_id="id",
        name="large_tool_name",
        artifact={"blob": "x" * 10000},
        additional_kwargs={"blob": "x" * 10000},
        response_metadata={"blob": "x" * 10000},
    )

    assert counter.count_message(decorated) == counter.count_message(plain)


def test_ai_tool_call_arguments_are_counted() -> None:
    counter = HeuristicTokenCounter()
    without_args = AIMessage(content="")
    with_args = AIMessage(
        content="",
        tool_calls=[{"name": "query", "args": {"q": "x" * 200}, "id": "call-1"}],
    )

    assert counter.count_message(with_args) > counter.count_message(without_args)


def test_ai_reasoning_content_is_not_counted() -> None:
    counter = HeuristicTokenCounter()
    plain = AIMessage(content="answer")
    with_reasoning = AIMessage(
        content="answer",
        additional_kwargs={"reasoning_content": "x" * 10000},
    )

    assert counter.count_message(with_reasoning) == counter.count_message(plain)


def test_count_history_uses_text_and_overhead() -> None:
    counter = HeuristicTokenCounter()
    history = [("user", "hi"), ("assistant", "ok")]

    assert counter.count_history(history) == 2 * MESSAGE_OVERHEAD_TOKENS + 2


@tool
def echo_tool(query: str) -> str:
    """Echo the query."""
    return query


def test_count_tools_uses_openai_tool_schema() -> None:
    counter = HeuristicTokenCounter()
    messages = [SystemMessage(content="sys"), HumanMessage(content="hi")]

    assert counter.count_tools([]) == 0
    assert counter.count_tools([echo_tool]) > 0
    assert counter.count_request(
        system_text="sys", messages=messages, tools=[echo_tool]
    ) == (
        REQUEST_OVERHEAD_TOKENS
        + counter.count_text("sys")
        + counter.count_messages(messages)
        + counter.count_tools([echo_tool])
    )
