"""AI 对话审计：内容策略、生命周期、状态归类与快照字段。"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from loguru import logger
from pydantic import ValidationError
from test_grounding import _hit, _run_stream

from app.core.config import Settings, get_settings
from app.modules.ai.audit import service as audit_service
from app.modules.ai.audit.content import (
    build_audit_steps,
    build_prompt_snapshot,
    enforce_snapshot_size,
    redact_secrets,
    sanitize_text,
)
from app.modules.ai.audit.model import (
    ChatAuditErrorCode,
    ChatAuditFinishReason,
    ChatAuditStatus,
)
from app.modules.ai.audit.schema import ChatAuditDetailOut
from app.modules.ai.audit.service import ChatAuditPayload, classify_exception
from app.modules.ai.chat import stream as stream_module
from app.modules.ai.chat.messages import count_retrieval_hits
from app.modules.ai.chat.metrics import ModelCallCounter
from app.modules.ai.chat.runtime import ChatStreamContext
from app.modules.ai.rag.grounding import abstain_message
from app.modules.ai.rag.retrieval import build_sources


class _BrokenSession:
    async def __aenter__(self):
        raise RuntimeError("db down")

    async def __aexit__(self, *_args):
        return False


class _Scalars:
    def __init__(self, values):
        self._values = values

    def all(self):
        return self._values


class _Result:
    def __init__(self, *, values=None, rowcount=0):
        self._values = values or []
        self.rowcount = rowcount

    def scalars(self):
        return _Scalars(self._values)


class _FakeAuditSession:
    def __init__(self):
        self.statements = []

    async def execute(self, statement):
        self.statements.append(statement)
        if len(self.statements) == 1:
            return _Result(values=[uuid4()])
        return _Result(rowcount=1)

    async def commit(self):
        return None


class _FakeSessionContext:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *_args):
        return False


class _FakeCleanupSession:
    def __init__(self):
        self.statements = []

    async def execute(self, statement):
        self.statements.append(statement)
        if len(self.statements) == 1:
            return _Result(values=[uuid4(), uuid4()])
        return _Result(rowcount=2)

    async def commit(self):
        return None


def _payload(*, content_mode: str = "summary") -> ChatAuditPayload:
    return ChatAuditPayload(
        request_id="req-1",
        trace_id="trace-1",
        client_request_id="client-1",
        content_mode=content_mode,
        started_at=datetime.now(UTC),
        agent_id=uuid4(),
        user_input="问题",
    )


def test_redact_secrets() -> None:
    text, hit = redact_secrets("api_key=sk-abcdefghijklmnop token=abc123 Bearer xyz.A")

    assert hit is True
    assert "sk-abcdefghijklmnop" not in text
    assert "abc123" not in text
    assert "xyz.A" not in text
    assert text.count("[REDACTED]") == 3

    header, _ = redact_secrets("Authorization: Bearer xyz.A")
    assert "xyz.A" not in header

    for secret_text in (
        '{"apiKey":"abc123"}',
        '{"accessToken":"abc123"}',
        '{"secretKey":"abc123"}',
        'password="correct horse battery staple"',
    ):
        redacted, secret_hit = redact_secrets(secret_text)
        assert secret_hit is True
        assert "abc123" not in redacted
        assert "correct horse battery staple" not in redacted


def test_sanitize_text_off_and_truncate() -> None:
    assert sanitize_text("hello", mode="off", limit=10) == (None, False)

    text, hit = sanitize_text("a" * 40, mode="summary", limit=20)
    assert hit is True
    assert text is not None and len(text) <= 20
    assert "TRUNCATED" in text


def test_prompt_snapshot_off_keeps_hash_only() -> None:
    snapshot = build_prompt_snapshot(
        mode="off",
        system_prompt="秘密提示词",
        history_messages=2,
        rewrite=None,
        hits=[],
        sources=[],
        assessment=None,
        grounding=False,
        no_evidence_note=False,
        abstained=False,
    )

    assert snapshot["system_prompt"] is None
    assert snapshot["system_prompt_len"] == len("秘密提示词")
    assert len(snapshot["system_prompt_sha256"]) == 64
    assert snapshot["history_messages"] == 2
    assert snapshot["retrieval"] is None


def test_prompt_snapshot_summary_redacts_hit_content() -> None:
    hits = [{"chunk_id": "c1", "document_id": "d1", "content": "api_key=super-secret"}]
    sources = build_sources(hits, 0)

    snapshot = build_prompt_snapshot(
        mode="summary",
        system_prompt="系统提示词",
        history_messages=0,
        rewrite=None,
        hits=hits,
        sources=sources,
        assessment=None,
        grounding=True,
        no_evidence_note=False,
        abstained=False,
    )

    hit = snapshot["retrieval"]["hits"][0]
    assert hit["content"] is not None
    assert "super-secret" not in hit["content"]
    assert "[REDACTED]" in hit["content"]
    assert hit["chunk_id"] == "c1"


def test_full_mode_uses_raw_hit_content() -> None:
    hits = [{"chunk_id": "c1", "document_id": "d1", "content": "x" * 600}]
    sources = build_sources(hits, 0)  # 默认上游只保留 200 字

    snapshot = build_prompt_snapshot(
        mode="full",
        system_prompt="",
        history_messages=0,
        rewrite=None,
        hits=hits,
        sources=sources,
        assessment=None,
        grounding=False,
        no_evidence_note=False,
        abstained=False,
    )

    assert len(snapshot["retrieval"]["hits"][0]["content"]) > 200


def test_count_retrieval_hits_includes_tool_retrieval() -> None:
    steps = [
        {"kind": "retrieval", "name": "knowledge_retrieval", "sources": [1, 2]},
        {"kind": "tool", "name": "knowledge_retrieval", "sources": [1, 2, 3]},
    ]

    assert count_retrieval_hits([1, 2], steps) == 5


def test_model_call_counter() -> None:
    counter = ModelCallCounter()
    counter.on_chat_model_start({}, [])

    assert counter.calls == 1


def test_audit_steps_off_strips_content_and_merges_input() -> None:
    steps = [
        {
            "step_id": "s1",
            "kind": "tool",
            "name": "demo",
            "status": "done",
            "output": "secret output",
            "result": {"a": 1},
            "sources": [{"content": "secret chunk"}],
        }
    ]

    off_steps = build_audit_steps(steps, {"s1": '{"q": "x"}'}, mode="off")
    assert off_steps is not None
    assert off_steps[0]["output"] is None
    assert off_steps[0]["result"] is None
    assert off_steps[0]["input"] is None
    assert off_steps[0]["sources"][0]["content"] is None

    summary_steps = build_audit_steps(steps, {"s1": '{"q": "x"}'}, mode="summary")
    assert summary_steps is not None
    assert summary_steps[0]["input"] == {"q": "x"}
    assert summary_steps[0]["output"] == "secret output"


def test_invalid_tool_input_falls_back_to_text() -> None:
    steps = [{"step_id": "s1", "kind": "tool", "name": "demo", "status": "done"}]

    result = build_audit_steps(steps, {"s1": "{not-json"}, mode="summary")

    assert result is not None
    assert result[0]["input"] == "{not-json"


def test_enforce_snapshot_size_marks_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_audit_max_snapshot_bytes", 20)
    snapshot = build_prompt_snapshot(
        mode="summary",
        system_prompt="a" * 100,
        history_messages=0,
        rewrite=None,
        hits=[],
        sources=[],
        assessment=None,
        grounding=False,
        no_evidence_note=False,
        abstained=False,
    )

    trimmed, steps = enforce_snapshot_size(snapshot, [{"output": "x"}], mode="summary")

    assert trimmed["truncated"] is True
    assert steps is None


def test_classify_exception() -> None:
    assert classify_exception(TimeoutError())[:2] == (
        ChatAuditStatus.TIMEOUT,
        ChatAuditFinishReason.TIMEOUT,
    )
    assert classify_exception(TimeoutError())[2] == ChatAuditErrorCode.LLM_TIMEOUT
    assert classify_exception(ValueError())[2] == ChatAuditErrorCode.LLM_ERROR

    class ToolBoom(Exception):
        pass

    assert classify_exception(ToolBoom())[2] == ChatAuditErrorCode.TOOL_ERROR


def test_audit_config_rejects_non_positive_retention() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_audit_retention_days=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_audit_retention_days=-1)


def test_apply_result_respects_content_mode() -> None:
    payload = _payload(content_mode="summary")
    payload.apply_result(
        status=ChatAuditStatus.SUCCESS,
        finish_reason=ChatAuditFinishReason.STOP,
        answer="api_key=abc123",
        reasoning="hidden reasoning",
        latency_ms=12,
    )

    assert payload.answer is not None
    assert "abc123" not in payload.answer
    assert payload.reasoning is None  # 默认 AI_AUDIT_STORE_REASONING=false
    assert payload.reasoning_len == len("hidden reasoning")

    off_payload = _payload(content_mode="off")
    off_payload.apply_result(
        status=ChatAuditStatus.FAILED,
        finish_reason=ChatAuditFinishReason.ERROR,
        answer="secret",
        reasoning="r",
        error_msg="token=abc",
    )

    assert off_payload.answer is None
    assert off_payload.reasoning is None
    assert off_payload.error_msg is not None
    assert "abc" not in off_payload.error_msg


async def test_start_turn_skips_db_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "ai_audit_enabled", False)

    def _no_db():
        raise AssertionError("审计关闭时不应访问数据库")

    monkeypatch.setattr(audit_service, "AsyncSessionLocal", _no_db)

    assert await audit_service.start_turn(_payload()) is None


async def test_start_turn_swallows_db_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "ai_audit_enabled", True)
    monkeypatch.setattr(audit_service, "AsyncSessionLocal", lambda: _BrokenSession())

    assert await audit_service.start_turn(_payload()) is None


async def test_finish_turn_swallows_db_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "ai_audit_enabled", True)
    monkeypatch.setattr(audit_service, "AsyncSessionLocal", lambda: _BrokenSession())
    payload = _payload()
    payload.apply_result(
        status=ChatAuditStatus.SUCCESS,
        finish_reason=ChatAuditFinishReason.STOP,
        answer="ok",
    )

    assert await audit_service.finish_turn(payload) is False


async def test_reconcile_stale_update_rechecks_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _FakeAuditSession()
    monkeypatch.setattr(
        audit_service, "AsyncSessionLocal", lambda: _FakeSessionContext(session)
    )

    await audit_service.reconcile_stale()

    update_sql = str(session.statements[1])
    assert "ai_chat_audit.status" in update_sql
    assert "ai_chat_audit.started_at" in update_sql


async def test_cleanup_expired_deletes_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _FakeCleanupSession()
    monkeypatch.setattr(
        audit_service, "AsyncSessionLocal", lambda: _FakeSessionContext(session)
    )

    deleted = await audit_service.cleanup_expired()

    assert deleted == 2
    assert len(session.statements) == 2
    assert "started_at" in str(session.statements[0])


def test_detail_schema_is_camel_case() -> None:
    detail = ChatAuditDetailOut(
        id=uuid4(),
        request_id="req-1",
        trace_id="trace-1",
        attempt=1,
        call_type="chat",
        status="success",
        started_at=datetime.now(UTC),
        content_mode="summary",
    )

    payload = detail.model_dump(by_alias=True)
    assert payload["requestId"] == "req-1"
    assert payload["traceId"] == "trace-1"
    assert payload["startedAt"] is not None
    assert payload["contentMode"] == "summary"


async def test_stream_audit_payload_on_normal_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    _events, llm, holder = await _run_stream(monkeypatch, hits=[_hit(0.9)], reply="好的")

    payload = holder["audits"][-1]
    assert payload.request_id == "req-test"
    assert payload.trace_id == "trace-test"
    assert payload.status == ChatAuditStatus.SUCCESS
    assert payload.finish_reason == ChatAuditFinishReason.STOP
    assert payload.answer == "好的"
    assert payload.hit_count == 1
    assert payload.model_call_count == 1
    assert payload.prompt_snapshot["retrieval"]["hit_count"] == 1
    assert payload.steps is not None and payload.steps[0]["kind"] == "retrieval"
    assert llm.calls == 1


async def test_stream_audit_payload_on_abstain(monkeypatch: pytest.MonkeyPatch) -> None:
    _events, llm, holder = await _run_stream(monkeypatch, hits=[])

    payload = holder["audits"][-1]
    assert payload.status == ChatAuditStatus.SUCCESS
    assert payload.finish_reason == ChatAuditFinishReason.ABSTAIN
    assert payload.answer == abstain_message()
    assert payload.hit_count == 0
    assert llm.calls == 0


async def test_stream_skips_snapshot_when_audit_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(get_settings(), "ai_audit_enabled", False)

    _events, _llm, holder = await _run_stream(monkeypatch, hits=[_hit(0.9)])

    assert holder["audits"] == []


async def test_record_usage_passes_request_id(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    async def fake_persist(**kwargs):
        captured.update(kwargs)
        return uuid4()

    monkeypatch.setattr(stream_module, "persist_usage", fake_persist)
    ctx = ChatStreamContext(
        agent_id=uuid4(),
        conv_id=None,
        model_code="fake",
        llm=object(),  # type: ignore[arg-type]
        config={},
        history=[],
        user_input="问题",
        request_id="req-usage-1",
    )

    await stream_module._record_usage(ctx, {"input_tokens": 1}, latency_ms=2)

    assert captured["request_id"] == "req-usage-1"


async def test_stdout_logs_never_contain_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]))
    try:
        await _run_stream(monkeypatch, hits=[_hit(0.9)], reply="SECRET_ANSWER")
    finally:
        logger.remove(sink_id)

    assert all("SECRET_ANSWER" not in message for message in messages)
