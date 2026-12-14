"""阶段 4：上下文预算、Guard、Query Rewrite 与审计接线。"""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.core.config import get_settings
from app.modules.ai.audit.model import ChatAuditErrorCode
from app.modules.ai.audit.service import classify_exception
from app.modules.ai.chat import service as service_module
from app.modules.ai.chat import stream as stream_module
from app.modules.ai.chat.context import (
    ContextBudgetMiddleware,
    ContextOverflowError,
    ContextOverflowReason,
    ContextPolicy,
    WindowSource,
)
from app.modules.ai.chat.context.estimator import default_token_counter
from app.modules.ai.chat.runtime import ChatStreamContext
from app.modules.ai.chat.service import AiChatService
from app.modules.ai.conversation.service import ChatTurnContext
from app.modules.ai.rag.query import LlmQueryRewriter, RewriteSource
from app.modules.ai.summary_context import SUMMARY_HISTORY_MARKER, SummaryContext
from app.modules.ai.tooling.registry import BUSINESS_DATA_QUERY_TOOL
from app.modules.ai.tooling.runtime import (
    build_agent_middleware,
    build_tool_budget_middleware,
)


def _policy(**overrides) -> ContextPolicy:
    values = {
        "budget_enabled": True,
        "context_window": 32768,
        "window_source": WindowSource.MODEL,
        "window_reason": "test",
        "max_output_tokens": 1024,
        "raw_max_output_tokens": 1024,
        "reserve_tokens": 0,
        "tool_schema_reserve_tokens": 0,
        "available_input_tokens": 31744,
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


class _CountingLlm:
    def __init__(self, reply: str = "好的") -> None:
        self.reply = reply
        self.calls = 0
        self.messages: list = []

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        self.messages = list(messages)
        return SimpleNamespace(content=self.reply, usage_metadata=None, additional_kwargs={})

    async def astream(self, messages, **kwargs):
        self.calls += 1
        self.messages = list(messages)
        yield SimpleNamespace(content=self.reply, usage_metadata=None, additional_kwargs={})


def _runtime(llm, policy: ContextPolicy | None = None):
    return SimpleNamespace(
        llm=llm,
        model_code="fake",
        model_instance_id=None,
        provider_id=None,
        provider_code=None,
        input_price=None,
        output_price=None,
        rewrite_llm=None,
        context_window=policy.context_window if policy else None,
        max_output_tokens=policy.max_output_tokens if policy else None,
        raw_max_output_tokens=policy.raw_max_output_tokens if policy else None,
        context_policy=policy,
    )


async def _noop(*args, **kwargs):
    return None


@pytest.mark.asyncio
async def test_sync_overflow_blocks_model_and_reports_context_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy(context_window=50, max_output_tokens=0)
    service = AiChatService(db=None)  # type: ignore[arg-type]
    service._load_agent_config = AsyncMock(
        return_value=(
            SimpleNamespace(name="a", organization_id=None, id=uuid4()),
            {"tools": [], "knowledge_ids": []},
        )
    )
    service._resolve_conversation = AsyncMock(
        return_value=ChatTurnContext(
            conversation_id=None, history=[], user_message_id=None
        )
    )
    service._build_llm = AsyncMock(return_value=_runtime(llm, policy))

    monkeypatch.setattr(service_module, "persist_usage", AsyncMock(return_value=None))
    monkeypatch.setattr(service_module, "start_turn", AsyncMock(return_value=None))
    monkeypatch.setattr(service_module, "finish_turn", AsyncMock(return_value=None))

    with pytest.raises(ContextOverflowError) as exc_info:
        await service.chat(uuid4(), "x" * 1000)

    assert exc_info.value.reason is ContextOverflowReason.INPUT
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_sync_long_history_is_trimmed_but_current_input_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy(context_window=200, max_output_tokens=0)
    service = AiChatService(db=None)  # type: ignore[arg-type]
    service._load_agent_config = AsyncMock(
        return_value=(
            SimpleNamespace(name="a", organization_id=None, id=uuid4()),
            {"tools": [], "knowledge_ids": []},
        )
    )
    history = [
        ("user", "旧问题" * 100),
        ("assistant", "旧回答" * 100),
    ]
    service._resolve_conversation = AsyncMock(
        return_value=ChatTurnContext(
            conversation_id=None, history=history, user_message_id=None
        )
    )
    service._build_llm = AsyncMock(return_value=_runtime(llm, policy))

    monkeypatch.setattr(service_module, "persist_usage", AsyncMock(return_value=None))
    monkeypatch.setattr(service_module, "start_turn", AsyncMock(return_value=None))
    monkeypatch.setattr(service_module, "finish_turn", AsyncMock(return_value=None))

    out = await service.chat(uuid4(), "当前问题")

    assert out.reply == "好的"
    assert llm.calls == 1
    assert [message.content for message in llm.messages] == ["当前问题"]


@pytest.mark.asyncio
async def test_stream_success_records_plan_and_guard_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy()
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=llm,
        config={},
        history=[],
        user_input="你好",
        started_at=time.perf_counter(),
        context_policy=policy,
    )
    captured: dict = {}

    async def capture(payload):
        captured["payload"] = payload
        return False

    monkeypatch.setattr(stream_module, "_save_reply", _noop)
    monkeypatch.setattr(stream_module, "_record_usage", _noop)
    monkeypatch.setattr(stream_module, "finish_turn", capture)

    events = [event async for event in stream_module.stream_chat(ctx)]

    assert [event.type for event in events] == ["meta", "delta", "done"]
    assert llm.calls == 1
    snapshot = captured["payload"].prompt_snapshot
    assert snapshot["context"]["estimated_input_tokens"] > 0
    assert snapshot["context"]["overflow_reason"] is None
    assert len(snapshot["guard"]) == 1
    assert snapshot["guard"][0]["overflow_reason"] is None


@pytest.mark.asyncio
async def test_stream_overflow_emits_one_error_and_one_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy(context_window=50, max_output_tokens=0)
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=llm,
        config={},
        history=[],
        user_input="x" * 1000,
        started_at=time.perf_counter(),
        context_policy=policy,
    )
    captured: dict = {}

    async def capture(payload):
        captured["payload"] = payload
        return False

    monkeypatch.setattr(stream_module, "_save_reply", _noop)
    monkeypatch.setattr(stream_module, "_record_usage", _noop)
    monkeypatch.setattr(stream_module, "finish_turn", capture)

    events = [event async for event in stream_module.stream_chat(ctx)]

    assert [event.type for event in events] == ["meta", "error", "done"]
    assert events[1].data.code == 1422
    assert events[2].data.finish_reason == "error"
    assert llm.calls == 0
    snapshot = captured["payload"].prompt_snapshot
    assert snapshot["context"]["overflow_reason"] == "input"
    assert snapshot["guard"] is None


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        (ContextOverflowReason.CONFIG, ChatAuditErrorCode.CONTEXT_CONFIG),
        (ContextOverflowReason.SYSTEM, ChatAuditErrorCode.CONTEXT_SYSTEM),
        (ContextOverflowReason.INPUT, ChatAuditErrorCode.CONTEXT_INPUT),
        (ContextOverflowReason.ACTIVE_TURN, ChatAuditErrorCode.CONTEXT_ACTIVE_TURN),
    ],
)
def test_context_overflow_reason_maps_to_audit_code(reason, code) -> None:
    status, finish_reason, error_code = classify_exception(ContextOverflowError(reason))

    assert status == "failed"
    assert finish_reason == "error"
    assert error_code == code


class _RewriteLlm:
    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[str] = []

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        self.prompts.append(messages[0].content)
        return SimpleNamespace(content="企业版退款申请流程是什么？")


@pytest.mark.asyncio
async def test_query_rewrite_drops_old_turns_to_fit_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "rag_query_rewrite_max_tokens", 10)
    monkeypatch.setattr(settings, "ai_context_reserve_tokens", 10)
    monkeypatch.setattr(settings, "rag_query_rewrite_history_rounds", 2)
    monkeypatch.setattr(settings, "ai_context_max_message_chars", 20)
    llm = _RewriteLlm()
    history = [
        ("user", "OLD" * 100),
        ("assistant", "OLD" * 100),
        ("user", "RECENT 问题？"),
        ("assistant", "RECENT 回答"),
    ]

    result = await LlmQueryRewriter(llm, context_window=600).process(
        "那这个怎么办？", history
    )

    assert result.source == RewriteSource.MODEL
    assert llm.calls == 1
    assert "OLD" not in llm.prompts[0]
    assert "RECENT 问题？" in llm.prompts[0]
    assert "那这个怎么办？" in llm.prompts[0]


@pytest.mark.asyncio
async def test_query_rewrite_overflow_returns_failure_without_calling_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "rag_query_rewrite_max_tokens", 1024)
    monkeypatch.setattr(settings, "ai_context_reserve_tokens", 1024)
    llm = _RewriteLlm()

    result = await LlmQueryRewriter(llm, context_window=100).process(
        "那这个怎么办？", [("user", "问题"), ("assistant", "回答")]
    )

    assert result.source == RewriteSource.FAILURE
    assert llm.calls == 0


def test_build_agent_middleware_can_leave_tool_limit_to_budget_stack() -> None:
    middleware = build_agent_middleware(
        {"tools": [BUSINESS_DATA_QUERY_TOOL]}, include_tool_limit=False
    )

    assert [type(item).__name__ for item in middleware] == ["ToolErrorMiddleware"]


def test_tool_stack_uses_one_call_limit_and_output_budget() -> None:
    stack = [
        ContextBudgetMiddleware(_policy()),
        *build_tool_budget_middleware(
            max_output_chars=100,
            max_result_tokens=100,
            max_tool_calls=2,
            count_text=default_token_counter().count_text,
            per_tool_limits={BUSINESS_DATA_QUERY_TOOL: 1},
        ),
        *build_agent_middleware(
            {"tools": [BUSINESS_DATA_QUERY_TOOL]}, include_tool_limit=False
        ),
    ]
    names = [type(item).__name__ for item in stack]

    assert names == [
        "ContextBudgetMiddleware",
        "ToolOutputBudgetMiddleware",
        "ToolCallCountMiddleware",
        "ToolErrorMiddleware",
    ]


@pytest.mark.asyncio
async def test_build_llm_separates_model_window_from_output_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = AiChatService(db=None)  # type: ignore[arg-type]
    provider_id = uuid4()
    instance = SimpleNamespace(
        id=uuid4(),
        code="model-x",
        status=1,
        max_tokens=100_000,
        input_price=None,
        output_price=None,
        provider_id=provider_id,
    )
    provider = SimpleNamespace(
        id=provider_id, code="provider-x", base_url=None, api_key=None
    )

    async def fake_instance(_instance_id):
        return instance

    async def fake_provider(_provider_id):
        return provider

    monkeypatch.setattr(service.instance_repo, "get_by_id", fake_instance)
    monkeypatch.setattr(service.provider_repo, "get_by_id", fake_provider)

    runtime = await service._build_llm(
        SimpleNamespace(id=uuid4(), model_id=instance.id),
        {"temperature": 0.7, "max_tokens": 12_000, "tools": []},
    )

    assert runtime.context_window == 100_000
    assert runtime.max_output_tokens == 8192
    assert runtime.llm.max_tokens == 8192


# ---- 阶段 5.5：摘要接入同步 / SSE / 工具模式 ----


def _summary_context() -> SummaryContext:
    return SummaryContext(
        content="较早摘要正文",
        version=2,
        covered_message_id=uuid4(),
        covered_message_count=4,
        stored_token_count=10,
    )


def _summary_history():
    full = [
        ("user", "旧问题"),
        ("assistant", "旧回答"),
        ("user", "新问题"),
        ("assistant", "新回答"),
    ]
    return full, full[2:]


@pytest.mark.asyncio
async def test_sync_summary_is_injected_once_and_not_in_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy()
    full, post = _summary_history()
    service = AiChatService(db=None)  # type: ignore[arg-type]
    service._load_agent_config = AsyncMock(
        return_value=(
            SimpleNamespace(name="a", organization_id=None, id=uuid4()),
            {"tools": [], "knowledge_ids": []},
        )
    )
    service._resolve_conversation = AsyncMock(
        return_value=ChatTurnContext(
            conversation_id=None,
            history=full,
            user_message_id=None,
            summary=_summary_context(),
            post_summary_history=post,
        )
    )
    service._build_llm = AsyncMock(return_value=_runtime(llm, policy))
    captured: dict = {}

    async def capture(payload):
        captured["payload"] = payload
        return False

    monkeypatch.setattr(service_module, "persist_usage", AsyncMock(return_value=None))
    monkeypatch.setattr(service_module, "start_turn", AsyncMock(return_value=None))
    monkeypatch.setattr(service_module, "finish_turn", capture)

    out = await service.chat(uuid4(), "当前问题")

    assert out.reply == "好的"
    assert llm.messages[0].content == SUMMARY_HISTORY_MARKER
    assert llm.messages[1].content == "较早摘要正文"
    assert "旧问题" not in [message.content for message in llm.messages]
    assert llm.messages[-1].content == "当前问题"
    system_texts = [
        message.content
        for message in llm.messages
        if type(message).__name__ == "SystemMessage"
    ]
    assert "较早摘要正文" not in system_texts

    context = captured["payload"].prompt_snapshot["context"]
    assert context["summary_planned"] is True
    assert context["summary_used"] is True
    assert context["summary_trimmed"] is False


@pytest.mark.asyncio
async def test_stream_summary_is_injected_and_audit_marks_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy()
    full, post = _summary_history()
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=llm,
        config={},
        history=full,
        user_input="当前问题",
        started_at=time.perf_counter(),
        context_policy=policy,
        summary=_summary_context(),
        post_summary_history=post,
    )
    captured: dict = {}

    async def capture(payload):
        captured["payload"] = payload
        return False

    monkeypatch.setattr(stream_module, "_save_reply", _noop)
    monkeypatch.setattr(stream_module, "_record_usage", _noop)
    monkeypatch.setattr(stream_module, "finish_turn", capture)

    events = [event async for event in stream_module.stream_chat(ctx)]

    assert [event.type for event in events] == ["meta", "delta", "done"]
    assert llm.messages[0].content == SUMMARY_HISTORY_MARKER
    assert llm.messages[1].content == "较早摘要正文"
    assert "旧问题" not in [message.content for message in llm.messages]

    context = captured["payload"].prompt_snapshot["context"]
    assert context["summary_planned"] is True
    assert context["summary_used"] is True
    assert context["summary_trimmed"] is False


@pytest.mark.asyncio
async def test_stream_summary_fallback_keeps_full_history_and_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy()
    full, _ = _summary_history()
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=llm,
        config={},
        history=full,
        user_input="当前问题",
        started_at=time.perf_counter(),
        context_policy=policy,
        summary_fallback_reason="cursor_unknown",
    )
    captured: dict = {}

    async def capture(payload):
        captured["payload"] = payload
        return False

    monkeypatch.setattr(stream_module, "_save_reply", _noop)
    monkeypatch.setattr(stream_module, "_record_usage", _noop)
    monkeypatch.setattr(stream_module, "finish_turn", capture)

    events = [event async for event in stream_module.stream_chat(ctx)]

    assert [event.type for event in events] == ["meta", "delta", "done"]
    assert "旧问题" in [message.content for message in llm.messages]
    context = captured["payload"].prompt_snapshot["context"]
    assert context["summary_planned"] is False
    assert context["summary_used"] is False
    assert context["summary_fallback_reason"] == "cursor_unknown"


@pytest.mark.asyncio
async def test_stream_tool_mode_builds_summary_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _CountingLlm()
    policy = _policy()
    full, post = _summary_history()
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=llm,
        config={"tools": ["knowledge_retrieval"], "knowledge_ids": []},
        history=full,
        user_input="当前问题",
        started_at=time.perf_counter(),
        context_policy=policy,
        summary=_summary_context(),
        post_summary_history=post,
    )
    captured: dict = {}

    async def fake_tool_mode(
        _ctx, _tools, system_text, messages, middleware, *args, **kwargs
    ):
        captured["system_text"] = system_text
        captured["messages"] = messages
        captured["middleware"] = middleware
        if False:
            yield None

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(stream_module, "_stream_tool_mode", fake_tool_mode)
    monkeypatch.setattr(stream_module, "_save_reply", noop)
    monkeypatch.setattr(stream_module, "_record_usage", noop)
    monkeypatch.setattr(stream_module, "finish_turn", noop)

    events = [event async for event in stream_module.stream_chat(ctx)]

    assert [event.type for event in events] == ["meta", "done"]
    messages = captured["messages"]
    assert sum(
        1 for message in messages if message.content == SUMMARY_HISTORY_MARKER
    ) == 1
    assert messages[1].content == "较早摘要正文"
    assert "较早摘要正文" not in captured["system_text"]
    assert captured["middleware"][0].history_message_count == len(messages) - 1
