"""阶段 5.3：Conversation Summary Trigger（配对、阈值、目标、触发流程）。"""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.core.config import Settings
from app.modules.ai.model import AiMessage
from app.modules.ai.summarization import trigger
from app.modules.ai.summarization.model import (
    SummaryRequestOutcome,
    SummaryStatus,
)
from app.modules.ai.summarization.trigger import (
    TurnSelection,
    pair_complete_turns,
    request_summary,
    select_summary_target,
    select_target,
    should_trigger,
    trigger_summary_after_turn,
    trigger_summary_safely,
)

CONV_ID = uuid4()


def _message(
    role: str,
    content: str,
    *,
    message_id: UUID | None = None,
    create_time: datetime | None = None,
) -> AiMessage:
    return AiMessage(
        id=message_id or uuid4(),
        conversation_id=CONV_ID,
        role=role,
        content=content,
        create_time=create_time or datetime.now(UTC),
    )


def _settings(**overrides) -> Settings:
    values = {
        "ai_summary_enabled": True,
        "ai_summary_trigger_tokens": 10**9,
        "ai_summary_trigger_turns": 2,
        "ai_summary_keep_recent_turns": 0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _pairs(count: int) -> list[tuple[AiMessage, AiMessage]]:
    return [(_message("user", f"u{i}"), _message("assistant", f"a{i}")) for i in range(count)]


def _selection(
    count: int, *, pending: tuple[AiMessage, ...] = ()
) -> TurnSelection:
    return TurnSelection(
        pairs=tuple(_pairs(count)),
        pending_users=pending,
        orphan_assistants=(),
    )


def _accounted(selection: TurnSelection, messages: list[AiMessage]) -> int:
    return (
        2 * len(selection.pairs)
        + len(selection.pending_users)
        + len(selection.orphan_assistants)
    )


# ---- 1. 配对与覆盖 ----


def test_pair_complete_turns_normal() -> None:
    u1, a1 = _message("user", "u1"), _message("assistant", "a1")
    u2, a2 = _message("user", "u2"), _message("assistant", "a2")
    messages = [u1, a1, u2, a2]
    selection = pair_complete_turns(messages)
    assert selection.pairs == ((u1, a1), (u2, a2))
    assert selection.pending_users == ()
    assert selection.orphan_assistants == ()
    assert _accounted(selection, messages) == len(messages)


def test_pair_complete_turns_trailing_user() -> None:
    u1, a1 = _message("user", "u1"), _message("assistant", "a1")
    u2 = _message("user", "u2")
    messages = [u1, a1, u2]
    selection = pair_complete_turns(messages)
    assert selection.pairs == ((u1, a1),)
    assert selection.pending_users == (u2,)
    assert _accounted(selection, messages) == len(messages)


def test_pair_complete_turns_consecutive_users() -> None:
    u1 = _message("user", "u1")
    u2 = _message("user", "u2")
    a2 = _message("assistant", "a2")
    messages = [u1, u2, a2]
    selection = pair_complete_turns(messages)
    assert selection.pairs == ((u2, a2),)
    assert selection.pending_users == (u1,)
    assert _accounted(selection, messages) == len(messages)


def test_pair_complete_turns_failed_turn() -> None:
    failed = _message("user", "failed")
    next_user = _message("user", "next")
    next_assistant = _message("assistant", "answer")
    messages = [failed, next_user, next_assistant]
    selection = pair_complete_turns(messages)
    assert selection.pairs == ((next_user, next_assistant),)
    assert selection.pending_users == (failed,)
    assert _accounted(selection, messages) == len(messages)


def test_pair_complete_turns_orphan_assistant() -> None:
    orphan = _message("assistant", "late")
    u1 = _message("user", "u1")
    a1 = _message("assistant", "a1")
    messages = [orphan, u1, a1]
    selection = pair_complete_turns(messages)
    assert selection.pairs == ((u1, a1),)
    assert selection.orphan_assistants == (orphan,)
    assert _accounted(selection, messages) == len(messages)


def test_pair_complete_turns_unknown_role_is_counted_as_orphan() -> None:
    unknown = _message("system", "x")
    u1 = _message("user", "u1")
    a1 = _message("assistant", "a1")
    messages = [unknown, u1, a1]
    selection = pair_complete_turns(messages)
    assert selection.pairs == ((u1, a1),)
    assert selection.orphan_assistants == (unknown,)
    assert _accounted(selection, messages) == len(messages)


# ---- 2. 阈值与目标 ----


def test_should_trigger_by_turn_threshold() -> None:
    assert should_trigger(_selection(2), _settings(ai_summary_trigger_turns=2))


def test_should_trigger_below_turn_threshold() -> None:
    assert not should_trigger(
        _selection(2), _settings(ai_summary_trigger_turns=3)
    )


def test_should_trigger_by_token_threshold() -> None:
    settings = _settings(
        ai_summary_trigger_turns=100,
        ai_summary_trigger_tokens=1,
    )
    assert should_trigger(_selection(2), settings)


def test_should_trigger_neither_threshold() -> None:
    settings = _settings(
        ai_summary_trigger_turns=100,
        ai_summary_trigger_tokens=10**9,
    )
    assert not should_trigger(_selection(2), settings)


def test_should_trigger_respects_keep_recent() -> None:
    settings = _settings(
        ai_summary_keep_recent_turns=2,
        ai_summary_trigger_turns=100,
        ai_summary_trigger_tokens=1,
    )
    assert not should_trigger(_selection(2), settings)


def test_should_trigger_counts_pending_user_tokens() -> None:
    pending = _message("user", "x" * 1000)
    settings = _settings(
        ai_summary_trigger_turns=100,
        ai_summary_trigger_tokens=200,
    )
    without = TurnSelection(
        pairs=tuple(_pairs(2)), pending_users=(), orphan_assistants=()
    )
    with_pending = TurnSelection(
        pairs=tuple(_pairs(2)), pending_users=(pending,), orphan_assistants=()
    )
    assert not should_trigger(without, settings)
    assert should_trigger(with_pending, settings)


def test_select_target_keeps_recent_two_turns() -> None:
    selection = _selection(3)
    target = select_target(selection, 2)
    assert target == selection.pairs[0][1].id


def test_select_target_keep_zero_uses_last_pair() -> None:
    selection = _selection(3)
    target = select_target(selection, 0)
    assert target == selection.pairs[-1][1].id


def test_select_target_returns_none_when_no_eligible_prefix() -> None:
    assert select_target(_selection(2), 2) is None
    assert select_target(_selection(0), 0) is None


# ---- 3. 触发判定（fake repo / session）----


class _FakeSummaryRepo:
    def __init__(self, db) -> None:
        self.db = db

    async def get_by_conversation(self, conversation_id: UUID):
        return _STATE["record"]


class _FakeMessageRepo:
    def __init__(self, db) -> None:
        self.db = db

    async def list_after(
        self, conversation_id: UUID, cursor_message_id, *, limit=None
    ):
        _STATE["limits"].append(limit)
        messages = _STATE["messages"]
        if messages is None or limit is None:
            return messages
        return messages[:limit]


_STATE: dict = {}


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    _STATE.clear()
    _STATE.update(
        {
            "record": None,
            "messages": [],
            "limits": [],
            "calls": [],
            "session": 0,
            "existing": None,
            "after": None,
            "outcome": SummaryRequestOutcome.REQUESTED,
        }
    )


def _patch_target_lookup(monkeypatch) -> None:
    monkeypatch.setattr(trigger, "ConversationSummaryRepository", _FakeSummaryRepo)
    monkeypatch.setattr(trigger, "MessageRepository", _FakeMessageRepo)


async def test_select_summary_target_disabled(monkeypatch) -> None:
    _patch_target_lookup(monkeypatch)
    _STATE["messages"] = [*_pairs(3)[0], *_pairs(3)[1], *_pairs(3)[2]]
    result = await select_summary_target(
        SimpleNamespace(), CONV_ID, _STATE["messages"][-1].id, _settings(ai_summary_enabled=False)
    )
    assert result is None


async def test_select_summary_target_cursor_missing(monkeypatch) -> None:
    _patch_target_lookup(monkeypatch)
    _STATE["record"] = SimpleNamespace(covered_through_message_id=uuid4())
    _STATE["messages"] = None
    result = await select_summary_target(
        SimpleNamespace(), CONV_ID, uuid4(), _settings()
    )
    assert result is None


async def test_select_summary_target_message_not_in_unsummarized(monkeypatch) -> None:
    _patch_target_lookup(monkeypatch)
    messages = [message for pair in _pairs(3) for message in pair]
    _STATE["messages"] = messages
    result = await select_summary_target(
        SimpleNamespace(), CONV_ID, uuid4(), _settings(ai_summary_trigger_turns=3)
    )
    assert result is None


async def test_select_summary_target_below_threshold(monkeypatch) -> None:
    _patch_target_lookup(monkeypatch)
    messages = [message for pair in _pairs(2) for message in pair]
    _STATE["messages"] = messages
    result = await select_summary_target(
        SimpleNamespace(), CONV_ID, messages[-1].id, _settings(ai_summary_trigger_turns=3)
    )
    assert result is None


async def test_select_summary_target_selects_eligible_prefix(monkeypatch) -> None:
    _patch_target_lookup(monkeypatch)
    pairs = _pairs(3)
    messages = [message for pair in pairs for message in pair]
    _STATE["messages"] = messages
    result = await select_summary_target(
        SimpleNamespace(),
        CONV_ID,
        messages[-1].id,
        _settings(ai_summary_trigger_turns=3, ai_summary_keep_recent_turns=2),
    )
    assert result == pairs[0][1].id


async def test_select_summary_target_full_window_uses_window_without_full_scan(
    monkeypatch,
) -> None:
    _patch_target_lookup(monkeypatch)
    pairs = _pairs(20)
    messages = [message for pair in pairs for message in pair]
    _STATE["messages"] = messages
    settings = _settings(
        ai_summary_max_batches_per_run=1,
        ai_summary_batch_max_turns=1,
        ai_summary_trigger_turns=6,
        ai_summary_keep_recent_turns=2,
    )
    # 触发窗口 = max(1*1*4, (6+2+1)*4) = 36 条；多读一条判断还有后续。
    result = await select_summary_target(
        SimpleNamespace(), CONV_ID, messages[-1].id, settings
    )
    assert _STATE["limits"] == [37]
    window_pairs = pairs[: 36 // 2]
    assert result == window_pairs[-2 - 1][1].id


# ---- 4. request_summary 决策矩阵与事务顺序 ----


class _FakeSession:
    def __init__(self) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def commit(self) -> None:
        _STATE["calls"].append("commit")

    async def rollback(self) -> None:
        _STATE["calls"].append("rollback")


class _FakeRequestRepo:
    def __init__(self, db) -> None:
        pass

    async def get_by_conversation(self, conversation_id: UUID):
        _STATE["calls"].append("get")
        if _STATE["session"] == 1:
            return _STATE["existing"]
        return _STATE["after"]

    async def get_or_create(self, conversation_id: UUID):
        _STATE["calls"].append("get_or_create")
        _STATE["existing"] = _STATE["after"]
        return _STATE["after"]

    async def request(self, conversation_id: UUID, *, target_message_id: UUID):
        _STATE["calls"].append("request")
        return _STATE["outcome"]


def _session_factory() -> _FakeSession:
    _STATE["session"] += 1
    return _FakeSession()


def _patch_request(monkeypatch) -> None:
    monkeypatch.setattr(trigger, "AsyncSessionLocal", _session_factory)
    monkeypatch.setattr(trigger, "ConversationSummaryRepository", _FakeRequestRepo)


async def test_request_summary_requested_and_first_read_order(monkeypatch) -> None:
    _patch_request(monkeypatch)
    target = uuid4()
    existing = SimpleNamespace(status=SummaryStatus.IDLE.value)
    after = SimpleNamespace(
        status=SummaryStatus.PENDING.value,
        requested_through_message_id=target,
    )
    _STATE.update({"existing": existing, "after": after})
    result = await request_summary(CONV_ID, target)
    assert result == target
    assert _STATE["calls"] == [
        "get",
        "commit",
        "request",
        "get",
        "commit",
    ]


async def test_request_summary_creates_missing_row(monkeypatch) -> None:
    _patch_request(monkeypatch)
    target = uuid4()
    _STATE.update(
        {
            "existing": None,
            "after": SimpleNamespace(
                status=SummaryStatus.PENDING.value,
                requested_through_message_id=target,
            ),
        }
    )
    assert await request_summary(CONV_ID, target) == target
    assert _STATE["calls"][:3] == ["get", "get_or_create", "commit"]


async def test_request_summary_stale_pending_reenqueues_latest(monkeypatch) -> None:
    _patch_request(monkeypatch)
    latest = uuid4()
    _STATE.update(
        {
            "existing": SimpleNamespace(status=SummaryStatus.PENDING.value),
            "after": SimpleNamespace(
                status=SummaryStatus.PENDING.value,
                requested_through_message_id=latest,
            ),
            "outcome": SummaryRequestOutcome.STALE_TARGET,
        }
    )
    assert await request_summary(CONV_ID, uuid4()) == latest


async def test_request_summary_stale_failed_does_not_enqueue(monkeypatch) -> None:
    _patch_request(monkeypatch)
    _STATE.update(
        {
            "existing": SimpleNamespace(status=SummaryStatus.FAILED.value),
            "after": SimpleNamespace(
                status=SummaryStatus.FAILED.value,
                requested_through_message_id=uuid4(),
            ),
            "outcome": SummaryRequestOutcome.STALE_TARGET,
        }
    )
    assert await request_summary(CONV_ID, uuid4()) is None


@pytest.mark.parametrize(
    "outcome",
    [
        SummaryRequestOutcome.ALREADY_COVERED,
        SummaryRequestOutcome.TARGET_NOT_FOUND,
        SummaryRequestOutcome.TARGET_CONVERSATION_MISMATCH,
        SummaryRequestOutcome.SUMMARY_NOT_FOUND,
    ],
)
async def test_request_summary_other_outcomes_do_not_enqueue(
    monkeypatch, outcome
) -> None:
    _patch_request(monkeypatch)
    _STATE.update(
        {
            "existing": SimpleNamespace(status=SummaryStatus.IDLE.value),
            "after": SimpleNamespace(
                status=SummaryStatus.IDLE.value,
                requested_through_message_id=None,
            ),
            "outcome": outcome,
        }
    )
    assert await request_summary(CONV_ID, uuid4()) is None


# ---- 5. trigger_summary_after_turn / safely ----


async def _noop_select(db, conversation_id, message_id, settings):
    return _STATE["target"]


async def _fake_request(conversation_id, target):
    _STATE["calls"].append("request_summary")
    return _STATE["request_result"]


async def test_trigger_summary_after_turn_enqueues(monkeypatch) -> None:
    target = uuid4()
    _STATE.update({"target": target, "request_result": target})
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings())
    monkeypatch.setattr(trigger, "AsyncSessionLocal", _session_factory)
    monkeypatch.setattr(trigger, "select_summary_target", _noop_select)
    monkeypatch.setattr(trigger, "request_summary", _fake_request)

    enqueued: list[tuple] = []

    async def fake_enqueue(name, *args):
        enqueued.append((name, args))

    from app.tasks import worker

    monkeypatch.setattr(worker, "enqueue_job", fake_enqueue)
    await trigger_summary_after_turn(CONV_ID, uuid4())
    assert enqueued == [("summarize_conversation", (CONV_ID.hex,))]


async def test_trigger_summary_after_turn_no_target(monkeypatch) -> None:
    _STATE["target"] = None
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings())
    monkeypatch.setattr(trigger, "AsyncSessionLocal", _session_factory)
    monkeypatch.setattr(trigger, "select_summary_target", _noop_select)
    from app.tasks import worker

    async def fail_enqueue(*args, **kwargs):
        raise AssertionError("不应入队")

    monkeypatch.setattr(worker, "enqueue_job", fail_enqueue)
    await trigger_summary_after_turn(CONV_ID, uuid4())


async def test_trigger_summary_after_turn_request_none(monkeypatch) -> None:
    _STATE.update({"target": uuid4(), "request_result": None})
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings())
    monkeypatch.setattr(trigger, "AsyncSessionLocal", _session_factory)
    monkeypatch.setattr(trigger, "select_summary_target", _noop_select)
    monkeypatch.setattr(trigger, "request_summary", _fake_request)
    from app.tasks import worker

    async def fail_enqueue(*args, **kwargs):
        raise AssertionError("不应入队")

    monkeypatch.setattr(worker, "enqueue_job", fail_enqueue)
    await trigger_summary_after_turn(CONV_ID, uuid4())


async def test_trigger_summary_after_turn_swallows_enqueue_error(monkeypatch) -> None:
    target = uuid4()
    _STATE.update({"target": target, "request_result": target})
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings())
    monkeypatch.setattr(trigger, "AsyncSessionLocal", _session_factory)
    monkeypatch.setattr(trigger, "select_summary_target", _noop_select)
    monkeypatch.setattr(trigger, "request_summary", _fake_request)
    from app.tasks import worker

    async def fail_enqueue(*args, **kwargs):
        raise RuntimeError("redis down")

    monkeypatch.setattr(worker, "enqueue_job", fail_enqueue)
    await trigger_summary_after_turn(CONV_ID, uuid4())


async def test_trigger_summary_after_turn_swallows_select_error(monkeypatch) -> None:
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings())
    monkeypatch.setattr(trigger, "AsyncSessionLocal", _session_factory)

    async def fail_select(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(trigger, "select_summary_target", fail_select)
    await trigger_summary_after_turn(CONV_ID, uuid4())


async def test_trigger_summary_safely_skips_none_and_disabled(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(trigger, "trigger_summary_after_turn", _record_call(calls))
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings(ai_summary_enabled=False))
    await trigger_summary_safely(None, uuid4())
    await trigger_summary_safely(CONV_ID, None)
    await trigger_summary_safely(CONV_ID, uuid4())
    assert calls == []


def _record_call(calls):
    async def inner(conversation_id, message_id):
        calls.append((conversation_id, message_id))
    return inner


async def test_trigger_summary_safely_calls_when_enabled(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(trigger, "trigger_summary_after_turn", _record_call(calls))
    monkeypatch.setattr(trigger, "get_settings", lambda: _settings())
    message_id = uuid4()
    await trigger_summary_safely(CONV_ID, message_id)
    assert calls == [(CONV_ID, message_id)]


async def test_trigger_summary_safely_swallows_timeout(monkeypatch) -> None:
    async def slow(conversation_id, message_id):
        await asyncio.sleep(0.05)

    monkeypatch.setattr(trigger, "trigger_summary_after_turn", slow)
    monkeypatch.setattr(
        trigger,
        "get_settings",
        lambda: _settings(ai_summary_trigger_timeout_ms=1),
    )
    await trigger_summary_safely(CONV_ID, uuid4())
