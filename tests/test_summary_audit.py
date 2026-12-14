"""阶段 5.6：摘要审计与用量旁路写入。"""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy.exc import IntegrityError

from app.modules.ai.summarization import audit as audit_module
from app.modules.ai.summarization.audit import (
    SummaryAuditPayload,
    record_summary_audit,
    record_summary_usage,
)
from app.modules.ai.summarization.model import (
    AiSummaryAudit,
    SummaryAuditErrorCode,
    SummaryAuditStatus,
)


class _FakeSession:
    def __init__(self, rows: list, *, enter_error: bool = False, commit_error=None):
        self.rows = rows
        self.enter_error = enter_error
        self.commit_error = commit_error

    async def __aenter__(self):
        if self.enter_error:
            raise RuntimeError("db down")
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    def add(self, row) -> None:
        self.rows.append(row)

    async def commit(self) -> None:
        if self.commit_error is not None:
            raise self.commit_error


def _payload(**overrides) -> SummaryAuditPayload:
    values = {
        "run_id": uuid4(),
        "conversation_id": uuid4(),
        "status": SummaryAuditStatus.SUCCESS,
        "started_at": datetime.now(UTC),
        "will_retry": False,
        "attempt": 2,
        "request_id": "job-1",
        "usage_record_id": uuid4(),
        "version_before": 3,
        "version_after": 4,
        "covered_through_message_id": uuid4(),
        "covered_message_count": 4,
        "total_covered_message_count": 4,
        "summary_token_count": 5,
        "input_tokens": 1,
        "output_tokens": 2,
        "total_tokens": 3,
        "degraded": True,
        "planned_batch_count": 2,
        "completed_batch_count": 2,
        "latency_ms": 120,
        "generation_latency_ms": 80,
        "model_instance_id": uuid4(),
        "model_code": "m",
        "provider_id": uuid4(),
        "provider_code": "p",
    }
    values.update(overrides)
    return SummaryAuditPayload(**values)


async def test_record_summary_audit_persists_all_fields(monkeypatch) -> None:
    rows: list = []
    monkeypatch.setattr(audit_module, "AsyncSessionLocal", lambda: _FakeSession(rows))
    payload = _payload()

    audit_id = await record_summary_audit(payload)

    assert audit_id is not None
    assert len(rows) == 1
    row = rows[0]
    assert row.id == audit_id
    assert row.run_id == payload.run_id
    assert row.conversation_id == payload.conversation_id
    assert row.status == SummaryAuditStatus.SUCCESS
    assert row.will_retry is False
    assert row.attempt == 2
    assert row.request_id == "job-1"
    assert row.usage_record_id == payload.usage_record_id
    assert row.version_before == 3
    assert row.version_after == 4
    assert row.covered_through_message_id == payload.covered_through_message_id
    assert row.covered_message_count == 4
    assert row.total_covered_message_count == 4
    assert row.summary_token_count == 5
    assert row.input_tokens == 1
    assert row.output_tokens == 2
    assert row.total_tokens == 3
    assert row.degraded is True
    assert row.planned_batch_count == 2
    assert row.completed_batch_count == 2
    assert row.latency_ms == 120
    assert row.generation_latency_ms == 80
    assert row.model_code == "m"
    assert row.provider_code == "p"


async def test_record_summary_audit_duplicate_is_swallowed(monkeypatch) -> None:
    rows: list = []
    monkeypatch.setattr(
        audit_module,
        "AsyncSessionLocal",
        lambda: _FakeSession(rows, commit_error=IntegrityError("stmt", "params", RuntimeError("dup"))),
    )

    assert await record_summary_audit(_payload()) is None


async def test_record_summary_audit_swallows_broken_session(monkeypatch) -> None:
    monkeypatch.setattr(
        audit_module,
        "AsyncSessionLocal",
        lambda: _FakeSession([], enter_error=True),
    )

    assert await record_summary_audit(_payload()) is None


async def test_record_summary_usage_forwards_fields(monkeypatch) -> None:
    captured: dict = {}
    expected_id = uuid4()

    async def fake_persist(**kwargs):
        captured.update(kwargs)
        return expected_id

    import app.modules.ai.chat.stream as stream_module

    monkeypatch.setattr(stream_module, "persist_usage", fake_persist)

    result = await record_summary_usage(
        input_tokens=1,
        output_tokens=2,
        total_tokens=3,
        conversation_id=uuid4(),
        call_type="summary",
        status=0,
        request_id="summary:abc",
        message_id=None,
    )

    assert result == expected_id
    assert captured["call_type"] == "summary"
    assert captured["status"] == 0
    assert captured["request_id"] == "summary:abc"
    assert captured["message_id"] is None


def test_summary_audit_table_shape() -> None:
    table = AiSummaryAudit.__table__

    assert AiSummaryAudit.__tablename__ == "ai_summary_audit"
    assert not table.foreign_keys
    assert {
        "uq_ai_summary_audit_run_id",
    } <= {constraint.name for constraint in table.constraints}
    assert {
        "ix_ai_summary_audit_request_id",
        "ix_ai_summary_audit_conversation_id",
    } <= {index.name for index in table.indexes}
    # run_id 唯一：一次执行最多一行
    run_id_col = table.c.run_id
    assert any(
        constraint.name == "uq_ai_summary_audit_run_id" and list(constraint.columns) == [run_id_col]
        for constraint in table.constraints
    )


def test_audit_status_and_error_code_sets() -> None:
    assert {
        SummaryAuditStatus.SUCCESS,
        SummaryAuditStatus.FAILED,
        SummaryAuditStatus.LEASE_LOST,
    } == {"success", "failed", "lease_lost"}
    assert {
        SummaryAuditErrorCode.COMMIT_REJECTED,
        SummaryAuditErrorCode.LEASE_LOST,
        SummaryAuditErrorCode.CONFIG_ERROR,
        SummaryAuditErrorCode.BUDGET_ERROR,
        SummaryAuditErrorCode.INPUT_ERROR,
        SummaryAuditErrorCode.OUTPUT_INVALID,
        SummaryAuditErrorCode.LLM_ERROR,
        SummaryAuditErrorCode.INTERNAL_ERROR,
    } == {
        "COMMIT_REJECTED",
        "LEASE_LOST",
        "CONFIG_ERROR",
        "BUDGET_ERROR",
        "INPUT_ERROR",
        "OUTPUT_INVALID",
        "LLM_ERROR",
        "INTERNAL_ERROR",
    }
