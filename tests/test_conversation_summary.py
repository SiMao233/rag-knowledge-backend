"""阶段 5.1：Conversation Summary 模型、位置比较、租约判定与游标切分。"""

from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import UniqueConstraint
from sqlalchemy.dialects import mysql

from app.modules.ai.model import AiMessage
from app.modules.ai.summarization.model import (
    AiConversationSummary,
    SummaryRequestOutcome,
    SummaryStatus,
)
from app.modules.ai.summarization.repository import (
    ConversationSummaryRepository,
    can_acquire_lease,
    can_renew_lease,
    can_write,
    is_after,
)
from app.modules.ai.summarization.trigger import pair_complete_turns
from app.modules.ai.summary_context import (
    is_complete_turn_assistant,
    split_by_cursor,
)

NOW = datetime(2026, 1, 1, 12, 0, 0)


def _record(**overrides) -> AiConversationSummary:
    values = {
        "conversation_id": uuid4(),
        "summary_version": 3,
        "status": SummaryStatus.IDLE.value,
        "lease_owner": None,
        "lease_expires_at": None,
    }
    values.update(overrides)
    return AiConversationSummary(**values)


# ---- ORM 约束与类型 ----


def test_summary_has_unique_conversation_constraint() -> None:
    names = {
        constraint.name
        for constraint in AiConversationSummary.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    assert "uq_ai_conversation_summary_conversation" in names


def test_conversation_id_cascades_from_conversation() -> None:
    (foreign_key,) = AiConversationSummary.__table__.c.conversation_id.foreign_keys
    assert foreign_key.column.table.name == "ai_conversation"
    assert foreign_key.ondelete == "CASCADE"


def test_summary_content_uses_mediumtext_on_mysql() -> None:
    column_type = AiConversationSummary.__table__.c.summary_content.type
    assert isinstance(column_type.dialect_impl(mysql.dialect()), mysql.MEDIUMTEXT)


def test_summary_column_defaults() -> None:
    columns = AiConversationSummary.__table__.c
    assert columns.summary_content.default.arg == ""
    assert columns.summary_version.default.arg == 0
    assert columns.covered_message_count.default.arg == 0
    assert columns.summary_token_count.default.arg == 0
    assert columns.status.default.arg == SummaryStatus.IDLE.value


def test_message_create_time_uses_microseconds_on_mysql() -> None:
    column_type = AiMessage.__table__.c.create_time.type
    implementation = column_type.dialect_impl(mysql.dialect())
    assert isinstance(implementation, mysql.DATETIME)
    assert implementation.fsp == 6


def test_enum_values() -> None:
    assert set(SummaryStatus.values()) == {"IDLE", "PENDING", "RUNNING", "FAILED"}
    assert set(SummaryRequestOutcome.values()) == {
        "requested",
        "already_covered",
        "stale_target",
        "target_not_found",
        "target_conversation_mismatch",
        "summary_not_found",
    }


# ---- 位置比较 ----


def test_is_after_orders_by_time_then_id() -> None:
    t0 = datetime(2026, 1, 1, 0, 0, 0)
    t1 = datetime(2026, 1, 1, 0, 0, 1)
    low = UUID(int=1)
    high = UUID(int=2)

    assert is_after((t1, low), (t0, high))
    assert not is_after((t0, high), (t1, low))
    assert is_after((t0, high), (t0, low))
    assert not is_after((t0, low), (t0, low))


def test_is_after_handles_microseconds() -> None:
    base = datetime(2026, 1, 1, 0, 0, 0)
    micro = datetime(2026, 1, 1, 0, 0, 0, 500000)
    message_id = uuid4()

    assert is_after((micro, message_id), (base, message_id))


def test_uuid_storage_preserves_python_order() -> None:
    bind = AiMessage.__table__.c.id.type.bind_processor(mysql.dialect())
    assert bind is not None
    message_ids = [uuid4() for _ in range(32)]
    assert [bind(value) for value in sorted(message_ids)] == sorted(
        bind(value) for value in message_ids
    )


# ---- 租约判定 ----


def test_acquire_lease_from_idle_pending_failed() -> None:
    for status in (SummaryStatus.IDLE, SummaryStatus.PENDING, SummaryStatus.FAILED):
        record = _record(status=status.value)
        assert can_acquire_lease(record, owner="w1", expected_version=3, now=NOW)


def test_acquire_lease_running_same_owner_with_active_lease() -> None:
    record = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW + timedelta(seconds=30),
    )
    assert can_acquire_lease(record, owner="w1", expected_version=3, now=NOW)


def test_acquire_lease_running_other_owner_with_active_lease_denied() -> None:
    record = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW + timedelta(seconds=30),
    )
    assert not can_acquire_lease(record, owner="w2", expected_version=3, now=NOW)


def test_acquire_lease_running_expired_lease_can_be_taken_over() -> None:
    record = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW - timedelta(seconds=1),
    )
    assert can_acquire_lease(record, owner="w2", expected_version=3, now=NOW)
    assert can_acquire_lease(record, owner="w1", expected_version=3, now=NOW)


def test_acquire_lease_rejects_version_mismatch() -> None:
    record = _record()
    assert not can_acquire_lease(record, owner="w1", expected_version=2, now=NOW)


def test_renew_lease_requires_active_lease() -> None:
    active = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW + timedelta(seconds=30),
    )
    assert can_renew_lease(active, owner="w1", now=NOW)
    assert not can_renew_lease(active, owner="w2", now=NOW)


def test_renew_lease_rejects_expired_lease_even_for_same_owner() -> None:
    expired = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW - timedelta(seconds=1),
    )
    assert not can_renew_lease(expired, owner="w1", now=NOW)


def test_renew_lease_rejects_non_running_status() -> None:
    record = _record(
        status=SummaryStatus.IDLE.value,
        lease_owner="w1",
        lease_expires_at=NOW + timedelta(seconds=30),
    )
    assert not can_renew_lease(record, owner="w1", now=NOW)


def test_write_requires_running_owner_version_and_active_lease() -> None:
    active = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW + timedelta(seconds=30),
    )
    assert can_write(active, owner="w1", expected_version=3, now=NOW)
    assert not can_write(active, owner="w2", expected_version=3, now=NOW)
    assert not can_write(active, owner="w1", expected_version=2, now=NOW)


def test_write_rejects_expired_lease_even_for_same_owner() -> None:
    expired = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW - timedelta(seconds=1),
    )
    assert not can_write(expired, owner="w1", expected_version=3, now=NOW)


# ---- 游标切分 ----


class _Message:
    def __init__(self, message_id: UUID) -> None:
        self.id = message_id


def test_split_without_cursor_returns_all_uncovered() -> None:
    messages = [_Message(uuid4()) for _ in range(3)]
    covered, remaining = split_by_cursor(messages, None)
    assert covered == []
    assert remaining == messages


def test_split_includes_cursor_in_covered() -> None:
    messages = [_Message(uuid4()) for _ in range(3)]
    covered, remaining = split_by_cursor(messages, messages[1].id)
    assert covered == messages[:2]
    assert remaining == messages[2:]


def test_split_at_tail_leaves_nothing_uncovered() -> None:
    messages = [_Message(uuid4()) for _ in range(2)]
    covered, remaining = split_by_cursor(messages, messages[-1].id)
    assert covered == messages
    assert remaining == []


def test_split_with_unknown_cursor_treats_all_uncovered() -> None:
    messages = [_Message(uuid4()) for _ in range(2)]
    covered, remaining = split_by_cursor(messages, uuid4())
    assert covered == []
    assert remaining == messages


def test_split_does_not_reorder_messages() -> None:
    messages = [_Message(uuid4()) for _ in range(3)]
    _, remaining = split_by_cursor(messages, messages[0].id)
    assert remaining == messages[1:]


# ---- 阶段 5.5：游标完整 Turn 边界与 5.4 配对规则一致 ----


class _RoledMessage:
    def __init__(self, role: str) -> None:
        self.id = uuid4()
        self.role = role
        self.content = role


@pytest.mark.parametrize(
    ("roles", "cursor_index"),
    [
        (("user", "assistant"), 1),
        (("user", "user", "assistant"), 2),
        (("assistant", "user", "assistant"), 2),
        (("user", "tool", "assistant"), 2),
        (("assistant",), 0),
        (("user", "assistant", "assistant"), 2),
        (("user", "assistant", "assistant", "user", "assistant"), 2),
        (("user", "user", "assistant", "assistant"), 3),
        (("user", "assistant", "user"), 2),
    ],
)
def test_cursor_boundary_matches_worker_pairing(
    roles: tuple[str, ...], cursor_index: int
) -> None:
    messages = [_RoledMessage(role) for role in roles]
    prefix = messages[: cursor_index + 1]
    selection = pair_complete_turns(prefix)
    expected = bool(selection.pairs) and selection.pairs[-1][1] is messages[cursor_index]

    assert is_complete_turn_assistant(messages, cursor_index) is expected


# ---- Repository 写方法与并发接管 ----


class _FakeResult:
    def __init__(self, record: AiConversationSummary) -> None:
        self.record = record

    def scalar_one_or_none(self) -> AiConversationSummary:
        return self.record


class _FakeSession:
    def __init__(self, record: AiConversationSummary) -> None:
        self.record = record
        self.flushed = 0

    async def execute(self, stmt):
        return _FakeResult(self.record)

    async def flush(self) -> None:
        self.flushed += 1


async def test_acquire_lease_same_owner_refreshes() -> None:
    record = _record(
        status=SummaryStatus.RUNNING.value,
        lease_owner="w1",
        lease_expires_at=NOW + timedelta(seconds=30),
        last_error="old",
    )
    repo = ConversationSummaryRepository(_FakeSession(record))
    acquired = await repo.acquire_lease(
        record.conversation_id,
        owner="w1",
        expected_version=3,
        now=NOW,
        lease_seconds=330,
    )
    assert acquired is True
    assert record.lease_expires_at == NOW + timedelta(seconds=330)
    assert record.last_error is None


async def test_mark_failed_rejected_after_takeover_and_commit() -> None:
    cursor = uuid4()
    record = _record(
        status=SummaryStatus.IDLE.value,
        lease_owner=None,
        lease_expires_at=None,
        summary_content="已提交的新摘要",
        covered_through_message_id=cursor,
        covered_message_count=8,
        summary_version=4,
    )
    repo = ConversationSummaryRepository(_FakeSession(record))
    marked = await repo.mark_failed(
        record.conversation_id,
        owner="worker-a",
        expected_version=3,
        error="boom",
        now=NOW,
    )
    assert marked is False
    assert record.status == SummaryStatus.IDLE.value
    assert record.summary_content == "已提交的新摘要"
    assert record.covered_through_message_id == cursor
    assert record.covered_message_count == 8
    assert record.summary_version == 4
    assert record.last_error is None


async def test_request_does_not_regress_requested_target(monkeypatch) -> None:
    conversation_id = uuid4()
    older, newer = uuid4(), uuid4()
    positions = {
        older: (NOW, older),
        newer: (NOW + timedelta(seconds=1), newer),
    }
    record = _record(
        conversation_id=conversation_id,
        status=SummaryStatus.PENDING.value,
    )
    repo = ConversationSummaryRepository(_FakeSession(record))

    async def fake_lock(conversation_id: UUID):
        return record

    async def fake_message_position(message_id: UUID):
        position = positions.get(message_id)
        return None if position is None else (position[0], position[1], conversation_id)

    async def fake_position_of(message_id: UUID | None):
        return None if message_id is None else positions.get(message_id)

    monkeypatch.setattr(repo, "_lock_summary", fake_lock)
    monkeypatch.setattr(repo, "_message_position", fake_message_position)
    monkeypatch.setattr(repo, "_position_of", fake_position_of)

    outcome = await repo.request(conversation_id, target_message_id=newer)
    assert outcome is SummaryRequestOutcome.REQUESTED
    assert record.requested_through_message_id == newer

    outcome = await repo.request(conversation_id, target_message_id=older)
    assert outcome is SummaryRequestOutcome.STALE_TARGET
    assert record.requested_through_message_id == newer


# ---- 阶段 5.4：遗留状态巡检 ----


class _RowsResult:
    def __init__(self, rows) -> None:
        self.rows = rows

    def all(self):
        return self.rows


class _UpdateResult:
    def __init__(self, rowcount: int) -> None:
        self.rowcount = rowcount


class _RecoverSession:
    """首次 execute 返回候选行，后续 execute 返回 UPDATE rowcount。"""

    def __init__(self, rows, rowcounts=()) -> None:
        self.rows = rows
        self.rowcounts = list(rowcounts)
        self.statements = []
        self._selected = False

    async def execute(self, stmt):
        self.statements.append(stmt)
        if not self._selected:
            self._selected = True
            return _RowsResult(self.rows)
        return _UpdateResult(self.rowcounts.pop(0))


def _candidate(*, status: str, conversation_id: UUID, requested=None):
    return SimpleNamespace(
        id=uuid4(),
        conversation_id=conversation_id,
        status=status,
        requested_through_message_id=requested,
    )


async def test_recover_stale_expired_running_with_requested_becomes_pending() -> None:
    conv_id = uuid4()
    session = _RecoverSession(
        [
            _candidate(
                status=SummaryStatus.RUNNING.value,
                conversation_id=conv_id,
                requested=uuid4(),
            )
        ],
        rowcounts=[1],
    )
    repo = ConversationSummaryRepository(session)

    recovered = await repo.recover_stale(
        now=NOW, pending_before=NOW - timedelta(seconds=330), limit=100
    )

    assert recovered == [conv_id]
    select_sql = str(session.statements[0])
    assert "ai_conversation_summary.status" in select_sql
    assert "lease_expires_at" in select_sql
    assert "LIMIT" in select_sql.upper()

    update_stmt = session.statements[1]
    update_sql = str(update_stmt)
    assert "ai_conversation_summary.status" in update_sql
    assert "lease_expires_at" in update_sql
    params = update_stmt.compile().params
    assert params["lease_owner"] is None
    assert params["last_error"] == "lease_expired"
    assert SummaryStatus.PENDING.value in params.values()
    assert SummaryStatus.FAILED.value in params.values()


async def test_recover_stale_expired_running_without_requested_not_enqueued() -> None:
    conv_id = uuid4()
    session = _RecoverSession(
        [_candidate(status=SummaryStatus.RUNNING.value, conversation_id=conv_id)],
        rowcounts=[1],
    )
    repo = ConversationSummaryRepository(session)

    recovered = await repo.recover_stale(
        now=NOW, pending_before=NOW - timedelta(seconds=330), limit=100
    )

    assert recovered == []
    params = session.statements[1].compile().params
    assert params["last_error"] == "lease_expired"
    assert SummaryStatus.FAILED.value in params.values()


async def test_recover_stale_skips_when_conditional_update_loses_race() -> None:
    conv_id = uuid4()
    session = _RecoverSession(
        [
            _candidate(
                status=SummaryStatus.RUNNING.value,
                conversation_id=conv_id,
                requested=uuid4(),
            )
        ],
        rowcounts=[0],
    )
    repo = ConversationSummaryRepository(session)

    recovered = await repo.recover_stale(
        now=NOW, pending_before=NOW - timedelta(seconds=330), limit=100
    )

    assert recovered == []


async def test_recover_stale_collects_stale_pending_and_touches_update_time() -> None:
    conv_id = uuid4()
    session = _RecoverSession(
        [
            _candidate(
                status=SummaryStatus.PENDING.value,
                conversation_id=conv_id,
                requested=uuid4(),
            )
        ],
        rowcounts=[1],
    )
    repo = ConversationSummaryRepository(session)

    recovered = await repo.recover_stale(
        now=NOW, pending_before=NOW - timedelta(seconds=330), limit=100
    )

    assert recovered == [conv_id]
    assert len(session.statements) == 2
    update_sql = str(session.statements[1])
    assert "update_time" in update_sql
    assert "ai_conversation_summary.status" in update_sql
    params = session.statements[1].compile().params
    assert params["update_time"] == NOW
    assert SummaryStatus.PENDING.value in params.values()


async def test_recover_stale_pending_loses_race_not_enqueued() -> None:
    conv_id = uuid4()
    session = _RecoverSession(
        [
            _candidate(
                status=SummaryStatus.PENDING.value,
                conversation_id=conv_id,
                requested=uuid4(),
            )
        ],
        rowcounts=[0],
    )
    repo = ConversationSummaryRepository(session)

    recovered = await repo.recover_stale(
        now=NOW, pending_before=NOW - timedelta(seconds=330), limit=100
    )

    assert recovered == []
