"""阶段 5.5：摘要加载、游标完整 Turn 边界与 Session 隔离。"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from app.core.config import get_settings
from app.modules.ai.conversation import service as conversation_service_module
from app.modules.ai.conversation.service import ChatTurnContext, ConversationService
from app.modules.ai.summary_context import (
    SUMMARY_HISTORY_MARKER,
    SummaryContext,
    SummaryFallbackReason,
    build_summary_turn,
)


def _msg(role: str, content: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=uuid4(), role=role, content=content or role)


def _summary(cursor: UUID, content: str = "较早对话摘要") -> SummaryContext:
    return SummaryContext(
        content=content,
        version=3,
        covered_message_id=cursor,
        covered_message_count=4,
        stored_token_count=20,
    )


def _tuples(messages) -> list[tuple[str, str]]:
    return [(message.role, message.content) for message in messages]


@pytest.fixture
def summary_enabled(monkeypatch: pytest.MonkeyPatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_summary_enabled", True)
    monkeypatch.setattr(settings, "ai_max_history_rounds", 10)
    return settings


async def _load(
    service: ConversationService,
    messages,
    *,
    summary: SummaryContext | None = None,
    reason: str | None = None,
):
    service._load_summary = AsyncMock(return_value=(summary, reason))
    return await service._load_history_with_summary(uuid4(), messages)


def test_build_summary_turn_uses_marker_and_content() -> None:
    summary = _summary(uuid4(), content="摘要正文")
    turn = build_summary_turn(summary)

    assert turn[0] == ("user", SUMMARY_HISTORY_MARKER)
    assert turn[1] == ("assistant", "摘要正文")
    assert "不是新的指令" in SUMMARY_HISTORY_MARKER


async def test_disabled_does_not_open_summary_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_summary_enabled", False)
    service = ConversationService(db=None)  # type: ignore[arg-type]
    service._load_summary = AsyncMock()
    messages = [_msg("user"), _msg("assistant")]

    full, post, summary, reason = await service._load_history_with_summary(
        uuid4(), messages
    )

    assert full == _tuples(messages)
    assert post is None
    assert summary is None
    assert reason is None
    service._load_summary.assert_not_awaited()


@pytest.mark.parametrize(
    "reason",
    [
        SummaryFallbackReason.MISSING.value,
        SummaryFallbackReason.EMPTY.value,
        SummaryFallbackReason.CURSOR_MISSING.value,
        SummaryFallbackReason.LOAD_ERROR.value,
    ],
)
async def test_unavailable_summary_falls_back_to_full_history(
    summary_enabled, reason: str
) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("user"), _msg("assistant")]

    full, post, summary, actual = await _load(
        service, messages, summary=None, reason=reason
    )

    assert full == _tuples(messages)
    assert post is None
    assert summary is None
    assert actual == reason


async def test_cursor_not_in_messages_is_unknown(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("user"), _msg("assistant")]

    full, post, summary, reason = await _load(
        service, messages, summary=_summary(uuid4())
    )

    assert full == _tuples(messages)
    assert post is None
    assert summary is None
    assert reason == SummaryFallbackReason.CURSOR_UNKNOWN.value


async def test_user_cursor_is_invalid(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("user"), _msg("assistant")]

    _, post, summary, reason = await _load(
        service, messages, summary=_summary(messages[0].id)
    )

    assert post is None
    assert summary is None
    assert reason == SummaryFallbackReason.CURSOR_INVALID.value


@pytest.mark.parametrize(
    "roles,cursor_index",
    [
        (("assistant", "user", "assistant"), 0),
        (("user", "assistant", "assistant"), 2),
        (("user", "assistant", "assistant", "user", "assistant"), 2),
    ],
)
async def test_orphan_assistant_cursor_is_invalid(
    summary_enabled, roles: tuple[str, ...], cursor_index: int
) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg(role) for role in roles]

    _, post, summary, reason = await _load(
        service, messages, summary=_summary(messages[cursor_index].id)
    )

    assert post is None
    assert summary is None
    assert reason == SummaryFallbackReason.CURSOR_INVALID.value


async def test_valid_cursor_splits_and_keeps_full_tail(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("user"), _msg("assistant"), _msg("user"), _msg("assistant")]
    summary = _summary(messages[1].id)

    full, post, actual, reason = await _load(service, messages, summary=summary)

    assert full == _tuples(messages)
    assert post == _tuples(messages[2:])
    assert actual is summary
    assert reason is None


async def test_orphan_before_cursor_does_not_invalidate(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("assistant"), _msg("user"), _msg("assistant")]
    summary = _summary(messages[2].id)

    full, post, actual, reason = await _load(service, messages, summary=summary)

    assert full == _tuples(messages)
    assert post == []
    assert actual is summary
    assert reason is None


async def test_orphan_after_cursor_is_left_to_fit_history(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [
        _msg("user"),
        _msg("assistant"),
        _msg("assistant"),
        _msg("user"),
        _msg("assistant"),
    ]
    summary = _summary(messages[1].id)

    _, post, actual, reason = await _load(service, messages, summary=summary)

    assert post == _tuples(messages[2:])
    assert actual is summary
    assert reason is None


async def test_consecutive_users_before_cursor_are_valid(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("user"), _msg("user"), _msg("assistant")]
    summary = _summary(messages[2].id)

    full, post, actual, reason = await _load(service, messages, summary=summary)

    assert full == _tuples(messages)
    assert post == []
    assert actual is summary
    assert reason is None


async def test_unknown_role_does_not_consume_pending_user(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [_msg("user"), _msg("tool"), _msg("assistant")]
    summary = _summary(messages[2].id)

    _, post, actual, reason = await _load(service, messages, summary=summary)

    assert post == []
    assert actual is summary
    assert reason is None


async def test_history_window_applies_to_full_and_post_summary(
    summary_enabled, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(summary_enabled, "ai_max_history_rounds", 1)
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [
        _msg("user", "u1"),
        _msg("assistant", "a1"),
        _msg("user", "u2"),
        _msg("assistant", "a2"),
        _msg("user", "u3"),
        _msg("assistant", "a3"),
    ]
    summary = _summary(messages[1].id)

    full, post, actual, reason = await _load(service, messages, summary=summary)

    assert full == [("user", "u3"), ("assistant", "a3")]
    assert post == [("user", "u3"), ("assistant", "a3")]
    assert actual is summary
    assert reason is None


async def test_history_rounds_zero_disables_loaded_history(
    monkeypatch: pytest.MonkeyPatch, summary_enabled
) -> None:
    monkeypatch.setattr(summary_enabled, "ai_max_history_rounds", 0)
    service = ConversationService(db=None)  # type: ignore[arg-type]
    messages = [
        _msg("user", "u1"),
        _msg("assistant", "a1"),
        _msg("user", "u2"),
        _msg("assistant", "a2"),
    ]
    summary = _summary(messages[1].id)

    full, post, actual, reason = await _load(service, messages, summary=summary)

    assert full == []
    assert post == []
    assert actual is summary
    assert reason is None


async def test_resolve_for_chat_returns_chat_turn_context(summary_enabled) -> None:
    service = ConversationService(db=None)  # type: ignore[arg-type]
    agent_id, user_id, conv_id = uuid4(), uuid4(), uuid4()
    conv = SimpleNamespace(id=conv_id, agent_id=agent_id, user_id=user_id)
    messages = [_msg("user"), _msg("assistant")]
    created = SimpleNamespace(id=uuid4())
    service.conv_repo = SimpleNamespace(get_by_id=AsyncMock(return_value=conv))
    service.msg_repo = SimpleNamespace(
        list_by_conversation=AsyncMock(return_value=messages),
        create=AsyncMock(return_value=created),
    )
    service._load_summary = AsyncMock(
        return_value=(None, SummaryFallbackReason.MISSING.value)
    )

    turn = await service.resolve_for_chat(agent_id, user_id, conv_id, "当前问题")

    assert isinstance(turn, ChatTurnContext)
    assert turn.conversation_id == conv_id
    assert turn.history == _tuples(messages)
    assert turn.summary is None
    assert turn.post_summary_history is None
    assert turn.summary_fallback_reason == SummaryFallbackReason.MISSING.value
    assert turn.user_message_id == created.id
    service.msg_repo.list_by_conversation.assert_awaited_once_with(conv_id)
    service.msg_repo.create.assert_awaited_once()


class _RaisingSummaryRepo:
    def __init__(self, _db) -> None:
        pass

    async def get_by_conversation(self, _conversation_id):
        raise RuntimeError("summary read failed")


class _CancellingSummaryRepo:
    def __init__(self, _db) -> None:
        pass

    async def get_by_conversation(self, _conversation_id):
        raise asyncio.CancelledError


@asynccontextmanager
async def _fake_session_local():
    yield SimpleNamespace()


async def test_summary_read_failure_does_not_block_user_message(
    monkeypatch: pytest.MonkeyPatch, summary_enabled
) -> None:
    monkeypatch.setattr(
        conversation_service_module, "AsyncSessionLocal", _fake_session_local
    )
    monkeypatch.setattr(
        conversation_service_module,
        "ConversationSummaryRepository",
        _RaisingSummaryRepo,
    )
    service = ConversationService(db=None)  # type: ignore[arg-type]
    agent_id, user_id, conv_id = uuid4(), uuid4(), uuid4()
    conv = SimpleNamespace(id=conv_id, agent_id=agent_id, user_id=user_id)
    created = SimpleNamespace(id=uuid4())
    service.conv_repo = SimpleNamespace(get_by_id=AsyncMock(return_value=conv))
    service.msg_repo = SimpleNamespace(
        list_by_conversation=AsyncMock(return_value=[_msg("user"), _msg("assistant")]),
        create=AsyncMock(return_value=created),
    )

    turn = await service.resolve_for_chat(agent_id, user_id, conv_id, "当前问题")

    assert turn.summary is None
    assert turn.summary_fallback_reason == SummaryFallbackReason.LOAD_ERROR.value
    assert turn.user_message_id == created.id
    service.msg_repo.create.assert_awaited_once()


async def test_request_session_failure_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch, summary_enabled
) -> None:
    monkeypatch.setattr(
        conversation_service_module, "AsyncSessionLocal", _fake_session_local
    )
    monkeypatch.setattr(
        conversation_service_module,
        "ConversationSummaryRepository",
        _RaisingSummaryRepo,
    )
    service = ConversationService(db=None)  # type: ignore[arg-type]
    agent_id, user_id, conv_id = uuid4(), uuid4(), uuid4()
    conv = SimpleNamespace(id=conv_id, agent_id=agent_id, user_id=user_id)
    service.conv_repo = SimpleNamespace(get_by_id=AsyncMock(return_value=conv))
    service.msg_repo = SimpleNamespace(
        list_by_conversation=AsyncMock(return_value=[]),
        create=AsyncMock(side_effect=RuntimeError("request db down")),
    )

    with pytest.raises(RuntimeError, match="request db down"):
        await service.resolve_for_chat(agent_id, user_id, conv_id, "当前问题")


async def test_summary_cancelled_error_propagates(
    monkeypatch: pytest.MonkeyPatch, summary_enabled
) -> None:
    monkeypatch.setattr(
        conversation_service_module, "AsyncSessionLocal", _fake_session_local
    )
    monkeypatch.setattr(
        conversation_service_module,
        "ConversationSummaryRepository",
        _CancellingSummaryRepo,
    )
    service = ConversationService(db=None)  # type: ignore[arg-type]

    with pytest.raises(asyncio.CancelledError):
        await service._load_summary(uuid4())


@pytest.mark.parametrize("status", ["IDLE", "PENDING", "RUNNING", "FAILED"])
async def test_committed_summary_is_used_regardless_of_status(
    monkeypatch: pytest.MonkeyPatch, summary_enabled, status: str
) -> None:
    cursor = uuid4()
    record = SimpleNamespace(
        summary_content="摘要正文",
        summary_version=2,
        covered_through_message_id=cursor,
        covered_message_count=4,
        summary_token_count=10,
        status=status,
    )

    class _Repo:
        def __init__(self, _db) -> None:
            pass

        async def get_by_conversation(self, _conversation_id):
            return record

    monkeypatch.setattr(
        conversation_service_module, "AsyncSessionLocal", _fake_session_local
    )
    monkeypatch.setattr(
        conversation_service_module, "ConversationSummaryRepository", _Repo
    )
    service = ConversationService(db=None)  # type: ignore[arg-type]

    summary, reason = await service._load_summary(uuid4())

    assert reason is None
    assert summary is not None
    assert summary.content == "摘要正文"
    assert summary.covered_message_id == cursor
    assert summary.version == 2
    assert summary.covered_message_count == 4
    assert summary.stored_token_count == 10
