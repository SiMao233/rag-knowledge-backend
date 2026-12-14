"""阶段 5.3：Conversation Summary Worker（转换、模型解析、重试与提交）。"""

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from arq import Retry

from app.core.config import Settings
from app.modules.ai.model import AiMessage
from app.modules.ai.summarization import service
from app.modules.ai.summarization.generator import (
    SummaryBatch,
    SummaryConfigError,
    SummaryConfigReason,
    SummaryInputError,
    SummaryLlmError,
    SummaryOutputInvalidError,
    SummaryResult,
    SummaryUsage,
)
from app.modules.ai.summarization.model import (
    SummaryAuditErrorCode,
    SummaryAuditStatus,
    SummaryStatus,
)
from app.modules.ai.summarization.prompts import SummaryMessage
from app.modules.ai.summarization.trigger import TurnSelection

CONV_ID = uuid4()
AGENT_ID = uuid4()
MODEL_ID = uuid4()
USER_ID = uuid4()
ORG_ID = uuid4()
PROVIDER_ID = uuid4()


def _settings(**overrides) -> Settings:
    values = {
        "ai_summary_enabled": True,
        "ai_summary_max_tries": 2,
        "ai_summary_lease_seconds": 330,
        "ai_default_model": "fallback",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _message(role: str, content: str, *, steps=None) -> AiMessage:
    return AiMessage(
        id=uuid4(),
        conversation_id=CONV_ID,
        role=role,
        content=content,
        steps=steps,
    )


def _pairs(count: int) -> list[tuple[AiMessage, AiMessage]]:
    return [(_message("user", f"u{i}"), _message("assistant", f"a{i}")) for i in range(count)]


def _record(
    *,
    status: str = SummaryStatus.PENDING.value,
    target: UUID | None = None,
    covered: UUID | None = None,
    content: str = "",
    count: int = 0,
    version: int = 3,
) -> SimpleNamespace:
    return SimpleNamespace(
        status=status,
        requested_through_message_id=target,
        covered_through_message_id=covered,
        summary_content=content,
        covered_message_count=count,
        summary_version=version,
    )


# ---- 1. 转换 ----


def test_source_label_formats_index_and_fallbacks() -> None:
    assert service._source_label({"index": 1, "document_name": "制度.pdf"}) == "[1] 制度.pdf"
    assert service._source_label({"index": 2, "knowledge_base_name": "知识库"}) == "[2] 知识库"
    assert service._source_label({"document_name": ""}) == "来源"
    assert service._source_label("bad") is None


def test_to_step_keeps_retrieval_and_tool_only() -> None:
    step = service._to_step(
        {
            "kind": "retrieval",
            "name": "knowledge_retrieval",
            "status": "done",
            "output": "片段",
            "sources": [{"index": 1, "document_name": "a.pdf"}],
            "result": {"kind": "table"},
        }
    )
    assert step is not None
    assert step.kind == "retrieval"
    assert step.output == "片段"
    assert step.sources == ("[1] a.pdf",)
    assert step.result == {"kind": "table"}
    assert service._to_step({"kind": "thinking", "name": "x"}) is None
    assert service._to_step({"kind": "tool", "name": "t", "output": ""}) is not None


def test_to_message_and_turn() -> None:
    user = _message("user", "问题", steps=[{"kind": "tool", "name": "x"}])
    assistant = _message(
        "assistant",
        "回答",
        steps=[{"kind": "tool", "name": "t", "output": "ok"}],
    )
    turn = service._to_turn((user, assistant))
    assert turn[0] == SummaryMessage(role="user", content="问题")
    assert turn[1].role == "assistant"
    assert turn[1].steps[0].name == "t"


def test_reason_of() -> None:
    assert service._reason_of(SummaryConfigError(SummaryConfigReason.INVALID_BUDGET, "x")) == "invalid_budget"
    assert service._reason_of(SummaryInputError("target_not_found")) == "target_not_found"
    assert service._reason_of(RuntimeError("x")) == "RuntimeError"


# ---- 2. 模型解析 ----


_MODEL: dict = {}


class _FakeConversationRepo:
    def __init__(self, db) -> None:
        pass

    async def get_by_id(self, conv_id: UUID):
        return _MODEL["conversation"]


class _FakeAgentRepo:
    def __init__(self, db) -> None:
        pass

    async def get_by_id(self, agent_id: UUID):
        return _MODEL["agent"]


class _FakeInstanceRepo:
    def __init__(self, db) -> None:
        pass

    async def get_by_id(self, instance_id: UUID):
        return _MODEL["instance"]


def _patch_model(monkeypatch) -> None:
    monkeypatch.setattr(service, "ConversationRepository", _FakeConversationRepo)
    monkeypatch.setattr(service, "AgentRepository", _FakeAgentRepo)
    monkeypatch.setattr(service, "ModelInstanceRepository", _FakeInstanceRepo)


@pytest.fixture(autouse=True)
def _reset_model() -> None:
    _MODEL.clear()
    _MODEL.update(
        {
            "conversation": SimpleNamespace(agent_id=AGENT_ID, user_id=USER_ID),
            "agent": SimpleNamespace(
                id=AGENT_ID,
                model_id=MODEL_ID,
                name="agent",
                organization_id=ORG_ID,
            ),
            "instance": SimpleNamespace(
                id=MODEL_ID,
                code="m",
                status=1,
                max_tokens=8192,
                input_price=Decimal("0.001"),
                output_price=Decimal("0.002"),
                provider=SimpleNamespace(
                    id=PROVIDER_ID,
                    code="provider",
                    base_url="https://opencode.example.com",
                    api_key="k",
                ),
            ),
        }
    )


async def test_resolve_model_uses_instance_and_chat_window(monkeypatch) -> None:
    _patch_model(monkeypatch)
    spec = await service._resolve_model(SimpleNamespace(), CONV_ID, _settings())
    assert spec.code == "m"
    assert spec.context_window == 8192
    assert spec.api_key == "k"
    assert spec.base_url == "https://opencode.example.com"
    assert spec.default_headers == {"x-opencode-session": CONV_ID.hex[:8]}
    # 用量维度必须完整传递：价格/供应商映射错会静默污染成本统计
    assert spec.user_id == USER_ID
    assert spec.agent_id == AGENT_ID
    assert spec.agent_name == "agent"
    assert spec.organization_id == ORG_ID
    assert spec.model_instance_id == MODEL_ID
    assert spec.provider_id == PROVIDER_ID
    assert spec.provider_code == "provider"
    assert spec.input_price == Decimal("0.001")
    assert spec.output_price == Decimal("0.002")


async def test_resolve_model_below_min_falls_back_to_default_window(monkeypatch) -> None:
    _patch_model(monkeypatch)
    _MODEL["instance"] = SimpleNamespace(
        id=MODEL_ID,
        code="m",
        status=1,
        max_tokens=1024,
        input_price=None,
        output_price=None,
        provider=None,
    )
    spec = await service._resolve_model(SimpleNamespace(), CONV_ID, _settings())
    assert spec.context_window == 32768


async def test_resolve_model_default_fallback(monkeypatch) -> None:
    _patch_model(monkeypatch)
    _MODEL["agent"] = SimpleNamespace(id=AGENT_ID, model_id=None, name="agent", organization_id=None)
    spec = await service._resolve_model(SimpleNamespace(), CONV_ID, _settings(ai_default_model="fallback"))
    assert spec.code == "fallback"
    assert spec.context_window == 32768
    assert spec.api_key is None
    assert spec.default_headers is None


@pytest.mark.parametrize(
    "conversation,agent,instance,default_model",
    [
        (None, None, None, "fallback"),
        (SimpleNamespace(agent_id=AGENT_ID), None, None, "fallback"),
        (
            SimpleNamespace(agent_id=AGENT_ID),
            SimpleNamespace(id=AGENT_ID, model_id=MODEL_ID),
            None,
            "fallback",
        ),
        (
            SimpleNamespace(agent_id=AGENT_ID),
            SimpleNamespace(id=AGENT_ID, model_id=MODEL_ID),
            SimpleNamespace(code="m", status=0, max_tokens=8192, provider=None),
            "fallback",
        ),
        (
            SimpleNamespace(agent_id=AGENT_ID),
            SimpleNamespace(id=AGENT_ID, model_id=None),
            None,
            "",
        ),
    ],
)
async def test_resolve_model_config_errors(monkeypatch, conversation, agent, instance, default_model) -> None:
    _patch_model(monkeypatch)
    _MODEL.update({"conversation": conversation, "agent": agent, "instance": instance})
    with pytest.raises(SummaryConfigError) as exc:
        await service._resolve_model(
            SimpleNamespace(),
            CONV_ID,
            _settings(ai_default_model=default_model),
        )
    assert exc.value.reason is SummaryConfigReason.LLM_NOT_CONFIGURED


# ---- 3. Worker 全流程（fake session / repo / LLM）----


_WORKER: dict = {}


class _FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    async def commit(self) -> None:
        _WORKER["calls"].append("commit")

    async def rollback(self) -> None:
        _WORKER["calls"].append("rollback")


class _FakeSummaryRepo:
    def __init__(self, db) -> None:
        pass

    async def get_by_conversation(self, conv_id: UUID):
        _WORKER["calls"].append("get")
        _WORKER["get_ids"].append(conv_id)
        return _WORKER["record"]

    async def acquire_lease(self, conv_id: UUID, **kwargs) -> bool:
        _WORKER["calls"].append("acquire")
        _WORKER["acquire_kwargs"] = kwargs
        return _WORKER["acquire"]

    async def renew_lease(self, conv_id: UUID, **kwargs) -> bool:
        _WORKER["calls"].append("renew_lease")
        _WORKER["renew_kwargs"].append(kwargs)
        return _WORKER["renew"]

    async def commit_summary(self, conv_id: UUID, **kwargs) -> bool:
        _WORKER["calls"].append("commit_summary")
        _WORKER["commit_kwargs"] = kwargs
        if _WORKER["commit"]:
            _WORKER["record"] = _WORKER["after_commit"]
        return _WORKER["commit"]

    async def mark_failed(self, conv_id: UUID, **kwargs) -> bool:
        _WORKER["calls"].append("mark_failed")
        _WORKER["mark_failed_kwargs"] = kwargs
        return _WORKER["mark_failed"]

    async def recover_stale(self, **kwargs) -> list[UUID]:
        _WORKER["calls"].append("recover_stale")
        _WORKER["recover_kwargs"] = kwargs
        return list(_WORKER["recover_ids"])


class _FakeMessageRepo:
    def __init__(self, db) -> None:
        pass

    async def list_after(self, conv_id: UUID, cursor_message_id, *, limit=None):
        _WORKER["calls"].append("list_after")
        _WORKER["list_limits"].append(limit)
        messages = _WORKER["messages"]
        if messages is None or limit is None:
            return messages
        return messages[:limit]


async def _fake_resolve(db, conv_id, settings):
    if _WORKER["model_error"] is not None:
        raise _WORKER["model_error"]
    return service._ModelSpec(
        code="m",
        context_window=8192,
        api_key=None,
        base_url=None,
        default_headers=None,
        user_id=USER_ID,
        agent_id=AGENT_ID,
        agent_name="agent",
        organization_id=ORG_ID,
        model_instance_id=MODEL_ID,
        provider_id=PROVIDER_ID,
        provider_code="provider",
        input_price=Decimal("0.001"),
        output_price=Decimal("0.002"),
    )


async def _fake_generate(llm, existing_summary, turns, budget, **kwargs):
    _WORKER["generate_kwargs"] = {
        "existing_summary": existing_summary,
        "turns": turns,
        "pending_users": kwargs.get("pending_users"),
    }
    before_batch = kwargs.get("before_batch")
    if before_batch is not None:
        for index in range(_WORKER["batch_calls"]):
            await before_batch(index)
    meter = kwargs.get("meter")
    if _WORKER["cancel"]:
        if meter is not None:
            meter.record_usage(_WORKER["partial_usage"])
            meter.completed_batches = _WORKER["partial_completed"]
        raise asyncio.CancelledError()
    if _WORKER["generate_error"] is not None:
        if meter is not None:
            meter.record_usage(_WORKER["partial_usage"])
            meter.completed_batches = _WORKER["partial_completed"]
        raise _WORKER["generate_error"]
    result = SummaryResult(
        summary="S",
        summary_token_count=5,
        batch_count=1,
        usage=SummaryUsage(total_tokens=10, estimated=False),
    )
    if meter is not None:
        meter.record_usage(result.usage)
        meter.completed_batches = result.batch_count
    return result


def _fake_plan_batches(turns, budget, counter=None) -> list[SummaryBatch]:
    size = _WORKER["batch_size"]
    items = list(turns)
    return [SummaryBatch(tuple(items[index : index + size]), 0) for index in range(0, len(items), size)]


async def _fake_enqueue(name, *args):
    if _WORKER["enqueue_error"] is not None:
        raise _WORKER["enqueue_error"]
    _WORKER["enqueued"].append((name, args))


async def _fake_audit(payload):
    if _WORKER["audit_error"] is not None:
        raise _WORKER["audit_error"]
    _WORKER["audits"].append(payload)
    return uuid4()


async def _fake_usage(**kwargs):
    _WORKER["usages"].append(kwargs)
    if _WORKER["usage_error"] is not None:
        raise _WORKER["usage_error"]
    return _WORKER["usage_return"]


def _patch_worker(monkeypatch) -> None:
    monkeypatch.setattr(service, "AsyncSessionLocal", lambda: _FakeSession())
    monkeypatch.setattr(service, "ConversationSummaryRepository", _FakeSummaryRepo)
    monkeypatch.setattr(service, "MessageRepository", _FakeMessageRepo)
    monkeypatch.setattr(service, "_resolve_model", _fake_resolve)
    monkeypatch.setattr(
        service,
        "resolve_summary_budget",
        lambda window, settings: SimpleNamespace(max_output_tokens=128, max_turns=20),
    )
    monkeypatch.setattr(service, "plan_summary_batches", _fake_plan_batches)
    monkeypatch.setattr(service, "build_summary_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(service, "generate_summary", _fake_generate)
    monkeypatch.setattr(service, "record_summary_audit", _fake_audit)
    monkeypatch.setattr(service, "record_summary_usage", _fake_usage)
    monkeypatch.setattr(service, "get_settings", lambda: _WORKER["settings"])
    from app.tasks import worker

    monkeypatch.setattr(worker, "enqueue_job", _fake_enqueue)


@pytest.fixture(autouse=True)
def _reset_worker() -> None:
    _WORKER.clear()
    _WORKER.update(
        {
            "settings": _settings(),
            "record": None,
            "after_commit": None,
            "messages": [],
            "acquire": True,
            "commit": True,
            "mark_failed": True,
            "renew": True,
            "batch_size": 99,
            "batch_calls": 1,
            "recover_ids": [],
            "generate_error": None,
            "cancel": False,
            "model_error": None,
            "enqueue_error": None,
            "calls": [],
            "get_ids": [],
            "enqueued": [],
            "audits": [],
            "usages": [],
            "audit_error": None,
            "usage_error": None,
            "usage_return": uuid4(),
            "partial_usage": SummaryUsage(),
            "partial_completed": 0,
            "list_limits": [],
            "renew_kwargs": [],
            "recover_kwargs": None,
            "generate_kwargs": None,
            "commit_kwargs": None,
            "mark_failed_kwargs": None,
            "acquire_kwargs": None,
        }
    )


def _setup_success(*, pending: bool = False) -> SimpleNamespace:
    pairs = _pairs(2)
    messages = [message for pair in pairs for message in pair]
    target = messages[-1].id
    _WORKER["record"] = _record(target=target)
    if pending:
        _WORKER["after_commit"] = _record(
            status=SummaryStatus.PENDING.value,
            target=uuid4(),
            covered=target,
            content="S",
            count=4,
            version=4,
        )
    else:
        _WORKER["after_commit"] = _record(
            status=SummaryStatus.IDLE.value,
            covered=target,
            content="S",
            count=4,
            version=4,
        )
    _WORKER["messages"] = messages
    return _WORKER["record"]


async def test_run_summary_task_disabled(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_enabled=False)
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": True, "skipped": "disabled"}
    assert _WORKER["calls"] == []


async def test_run_summary_task_invalid_uuid(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    result = await service.run_summary_task({}, "not-a-uuid")
    assert result == {"ok": False, "reason": "invalid_conversation_id"}
    assert _WORKER["calls"] == []


async def test_run_summary_task_summary_missing(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": True, "skipped": "summary_missing"}


async def test_run_summary_task_not_pending(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _WORKER["record"] = _record(status=SummaryStatus.IDLE.value, target=uuid4())
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": True, "skipped": "not_pending"}


async def test_run_summary_task_target_missing(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _WORKER["record"] = _record(target=None)
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": True, "skipped": "target_missing"}


async def test_run_summary_task_lease_not_acquired(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["acquire"] = False
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": True, "skipped": "lease_not_acquired"}
    assert _WORKER["generate_kwargs"] is None
    assert "commit_summary" not in _WORKER["calls"]


async def test_run_summary_task_success_commits(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    record = _setup_success()
    result = await service.run_summary_task({"job_id": "job-1", "job_try": 1}, CONV_ID.hex)
    assert result["ok"] is True
    assert result["covered_message_count"] == 4
    assert _WORKER["commit_kwargs"]["covered_through_message_id"] == (record.requested_through_message_id)
    assert _WORKER["commit_kwargs"]["covered_message_count"] == 4
    assert _WORKER["commit_kwargs"]["expected_version"] == 3
    assert _WORKER["acquire_kwargs"]["owner"] == "summary:job-1"
    assert all(isinstance(value, UUID) for value in _WORKER["get_ids"])
    assert "mark_failed" not in _WORKER["calls"]
    assert _WORKER["enqueued"] == []


async def test_run_summary_task_only_processes_prefix_through_target(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    pairs = _pairs(2)
    messages = [message for pair in pairs for message in pair]
    target = messages[1].id
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.IDLE.value,
        covered=target,
        content="S",
        count=2,
        version=4,
    )
    _WORKER["messages"] = messages
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result["covered_message_count"] == 2
    assert len(_WORKER["generate_kwargs"]["turns"]) == 1
    assert _WORKER["commit_kwargs"]["covered_through_message_id"] == target


async def test_run_summary_task_counts_orphan_assistant_without_passing_it(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    orphan = _message("assistant", "迟到回复")
    user = _message("user", "next")
    assistant = _message("assistant", "answer")
    target = assistant.id
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.IDLE.value,
        covered=target,
        content="S",
        count=3,
        version=4,
    )
    _WORKER["messages"] = [orphan, user, assistant]
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result["covered_message_count"] == 3
    assert result["processed_pair_count"] == 1
    assert result["skipped_orphan_assistant_count"] == 1
    assert result["unprocessed_message_count"] == 0
    assert len(_WORKER["generate_kwargs"]["turns"]) == 1
    assert _WORKER["generate_kwargs"]["pending_users"] == ()


async def test_run_summary_task_success_reenqueues_pending(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success(pending=True)
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result["ok"] is True
    assert _WORKER["enqueued"] == [("summarize_conversation", (CONV_ID.hex,))]


async def test_run_summary_task_commit_rejected(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["commit"] = False
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "skipped": "lease_lost"}
    assert "mark_failed" not in _WORKER["calls"]
    assert _WORKER["enqueued"] == []


async def test_run_summary_task_budget_error_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryConfigError(SummaryConfigReason.INVALID_BUDGET, "x")
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "invalid_budget"}
    assert _WORKER["mark_failed_kwargs"]["expected_version"] == 3
    assert "commit_summary" not in _WORKER["calls"]


async def test_run_summary_task_output_invalid_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryOutputInvalidError("structure")
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "structure"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_target_not_found_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["record"] = _record(target=uuid4())
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "target_not_found"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_cursor_missing_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["messages"] = None
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "cursor_not_found"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_coverage_mismatch_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    messages = _WORKER["messages"]
    monkeypatch.setattr(
        service,
        "pair_complete_turns",
        lambda prefix: TurnSelection(
            pairs=((messages[0], messages[1]),),
            pending_users=(),
            orphan_assistants=(),
        ),
    )
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "coverage_mismatch"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_llm_error_retries_then_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryLlmError(0, "x")
    with pytest.raises(Retry):
        await service.run_summary_task({"job_try": 1}, CONV_ID.hex)
    assert "mark_failed" not in _WORKER["calls"]
    _WORKER["calls"].clear()
    result = await service.run_summary_task({"job_try": 2}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "llm_error"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_unexpected_error_retries_then_marks_failed(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = RuntimeError("boom")
    with pytest.raises(Retry):
        await service.run_summary_task({"job_try": 1}, CONV_ID.hex)
    _WORKER["calls"].clear()
    result = await service.run_summary_task({"job_try": 2}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "RuntimeError"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_mark_failed_rejected(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = RuntimeError("boom")
    _WORKER["mark_failed"] = False
    result = await service.run_summary_task({"job_try": 2}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "RuntimeError"}
    assert _WORKER["mark_failed_kwargs"]["expected_version"] == 3


async def test_run_summary_task_model_error_marks_failed(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["model_error"] = SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "x")
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result == {"ok": False, "reason": "llm_not_configured"}
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_passes_pending_users(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    failed = _message("user", "failed")
    user = _message("user", "next")
    assistant = _message("assistant", "answer")
    target = assistant.id
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.IDLE.value,
        covered=target,
        content="S",
        count=3,
        version=4,
    )
    _WORKER["messages"] = [failed, user, assistant]
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result["covered_message_count"] == 3
    assert result["processed_pair_count"] == 1
    assert result["pending_user_count"] == 1
    assert result["unprocessed_message_count"] == 0
    pending = _WORKER["generate_kwargs"]["pending_users"]
    assert len(pending) == 1
    assert pending[0].content == "failed"


async def test_run_summary_task_swallows_followup_enqueue_error(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success(pending=True)
    _WORKER["enqueue_error"] = RuntimeError("redis down")
    result = await service.run_summary_task({}, CONV_ID.hex)
    assert result["ok"] is True


# ---- 4. 阶段 5.4：批次上限、部分提交、续租与巡检 ----


async def test_run_summary_task_limits_batches_and_commits_boundary(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_max_batches_per_run=2)
    _WORKER["batch_size"] = 1
    _WORKER["batch_calls"] = 2
    pairs = _pairs(4)
    messages = [message for pair in pairs for message in pair]
    target = messages[-1].id
    boundary = messages[3].id
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.PENDING.value,
        target=target,
        covered=boundary,
        content="S",
        count=4,
        version=4,
    )
    _WORKER["messages"] = messages

    result = await service.run_summary_task({"job_id": "job-cap"}, CONV_ID.hex)

    assert result["ok"] is True
    assert result["processed_pair_count"] == 2
    assert result["covered_message_count"] == 4
    assert result["unprocessed_message_count"] == 4
    assert len(_WORKER["generate_kwargs"]["turns"]) == 2
    assert _WORKER["commit_kwargs"]["covered_through_message_id"] == boundary
    assert _WORKER["commit_kwargs"]["covered_message_count"] == 4
    assert _WORKER["enqueued"] == [("summarize_conversation", (CONV_ID.hex,))]
    assert len(_WORKER["renew_kwargs"]) == 2


async def test_run_summary_task_target_beyond_window_processes_window(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_max_batches_per_run=1, ai_summary_batch_max_turns=1)
    pairs = _pairs(3)
    messages = [message for pair in pairs for message in pair]
    target = messages[-1].id
    boundary = messages[1].id
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.PENDING.value,
        target=target,
        covered=boundary,
        content="S",
        count=2,
        version=4,
    )
    _WORKER["messages"] = messages
    _WORKER["batch_size"] = 1
    _WORKER["batch_calls"] = 1

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result["ok"] is True
    assert result["covered_message_count"] == 2
    assert _WORKER["list_limits"] == [4]
    assert _WORKER["commit_kwargs"]["covered_through_message_id"] == boundary
    assert _WORKER["enqueued"] == [("summarize_conversation", (CONV_ID.hex,))]


async def test_run_summary_task_no_complete_turns_does_not_load_unbounded(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_max_batches_per_run=1, ai_summary_batch_max_turns=1)
    messages = [_message("assistant", f"a{index}") for index in range(4)]
    _WORKER["record"] = _record(target=messages[-1].id)
    _WORKER["messages"] = messages

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "no_complete_turns"}
    assert _WORKER["list_limits"] == [4]
    assert "commit_summary" not in _WORKER["calls"]
    assert "mark_failed" in _WORKER["calls"]


async def test_run_summary_task_passes_only_pending_users_before_boundary(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_max_batches_per_run=1, ai_summary_batch_max_turns=1)
    superseded = _message("user", "superseded")
    user = _message("user", "paired")
    assistant = _message("assistant", "answer")
    trailing = _message("user", "trailing")
    target = uuid4()  # 目标在窗口之后
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.PENDING.value,
        target=target,
        covered=assistant.id,
        content="S",
        count=3,
        version=4,
    )
    _WORKER["messages"] = [superseded, user, assistant, trailing]
    _WORKER["batch_size"] = 1
    _WORKER["batch_calls"] = 1

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result["ok"] is True
    assert result["covered_message_count"] == 3
    assert result["pending_user_count"] == 1
    assert result["unprocessed_message_count"] == 1
    pending = _WORKER["generate_kwargs"]["pending_users"]
    assert [message.content for message in pending] == ["superseded"]
    assert _WORKER["commit_kwargs"]["covered_through_message_id"] == assistant.id


async def test_run_summary_task_renews_lease_between_batches(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_max_batches_per_run=2)
    _WORKER["batch_size"] = 1
    _WORKER["batch_calls"] = 2
    pairs = _pairs(2)
    messages = [message for pair in pairs for message in pair]
    target = messages[-1].id
    _WORKER["record"] = _record(target=target)
    _WORKER["after_commit"] = _record(
        status=SummaryStatus.IDLE.value,
        covered=target,
        content="S",
        count=4,
        version=4,
    )
    _WORKER["messages"] = messages

    result = await service.run_summary_task({"job_id": "job-renew"}, CONV_ID.hex)

    assert result["ok"] is True
    assert len(_WORKER["renew_kwargs"]) == 2
    assert all(kwargs["owner"] == "summary:job-renew" for kwargs in _WORKER["renew_kwargs"])
    assert _WORKER["calls"].count("renew_lease") == 2


async def test_run_summary_task_renew_failure_aborts_without_commit(
    monkeypatch,
) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["renew"] = False

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result == {"ok": False, "skipped": "lease_lost"}
    assert "commit_summary" not in _WORKER["calls"]
    assert "mark_failed" not in _WORKER["calls"]
    assert _WORKER["enqueued"] == []


async def test_recover_stale_summaries_disabled(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _WORKER["settings"] = _settings(ai_summary_enabled=False)

    assert await service.recover_stale_summaries() == 0
    assert _WORKER["calls"] == []
    assert _WORKER["enqueued"] == []


async def test_recover_stale_summaries_enqueues_candidates(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    ids = [uuid4(), uuid4()]
    _WORKER["recover_ids"] = ids

    assert await service.recover_stale_summaries() == 2

    assert "recover_stale" in _WORKER["calls"]
    assert _WORKER["recover_kwargs"]["limit"] == 100
    assert _WORKER["recover_kwargs"]["now"] > _WORKER["recover_kwargs"]["pending_before"]
    assert _WORKER["enqueued"] == [("summarize_conversation", (conv_id.hex,)) for conv_id in ids]


async def test_recover_stale_summaries_stops_on_enqueue_error(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _WORKER["recover_ids"] = [uuid4(), uuid4()]
    _WORKER["enqueue_error"] = RuntimeError("redis down")

    assert await service.recover_stale_summaries() == 0
    assert _WORKER["enqueued"] == []


# ---- 5. 阶段 5.6：审计、run_id、重试与部分用量 ----


def test_retry_plan_uses_job_try_and_safe_fallback() -> None:
    assert service._retry_plan({"job_try": 1}, 2, retryable=True) == (1, True)
    assert service._retry_plan({"job_try": 2}, 2, retryable=True) == (2, False)
    assert service._retry_plan({"job_try": 1}, 3, retryable=True) == (1, True)
    assert service._retry_plan({"job_try": 2}, 3, retryable=True) == (2, True)
    assert service._retry_plan({"job_try": 3}, 3, retryable=True) == (3, False)
    assert service._retry_plan({"job_try": 1}, 2, retryable=False) == (1, False)
    assert service._retry_plan({}, 2, retryable=True) == (1, False)
    assert service._retry_plan({"job_try": "bad"}, 2, retryable=True) == (1, False)
    assert service._retry_plan({"job_try": 0}, 2, retryable=True) == (1, False)


async def test_success_writes_audit_and_usage(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    record = _setup_success()

    result = await service.run_summary_task({"job_id": "job-1", "job_try": 1}, CONV_ID.hex)

    assert result["ok"] is True
    assert len(_WORKER["audits"]) == 1
    payload = _WORKER["audits"][0]
    assert payload.status == SummaryAuditStatus.SUCCESS
    assert payload.will_retry is False
    assert payload.version_before == 3
    assert payload.version_after == 4
    assert payload.covered_through_message_id == record.requested_through_message_id
    assert payload.covered_message_count == 4
    assert payload.total_covered_message_count == 4
    assert payload.summary_token_count == 5
    assert payload.planned_batch_count == 1
    assert payload.completed_batch_count == 1
    assert payload.total_tokens == 10
    assert payload.degraded is False
    assert payload.request_id == "job-1"
    assert payload.attempt == 1
    assert payload.run_id is not None
    assert payload.latency_ms is not None
    assert payload.generation_latency_ms is not None

    assert len(_WORKER["usages"]) == 1
    usage = _WORKER["usages"][0]
    assert usage["call_type"] == "summary"
    assert usage["status"] == 1
    assert usage["message_id"] is None
    assert usage["conversation_id"] == CONV_ID
    assert usage["model_code"] == "m"
    assert usage["total_tokens"] == 10
    assert usage["user_id"] == USER_ID
    assert usage["agent_id"] == AGENT_ID
    assert usage["agent_name"] == "agent"
    assert usage["organization_id"] == ORG_ID
    assert usage["model_instance_id"] == MODEL_ID
    assert usage["provider_id"] == PROVIDER_ID
    assert usage["provider_code"] == "provider"
    assert usage["input_price"] == Decimal("0.001")
    assert usage["output_price"] == Decimal("0.002")
    assert usage["request_id"] == f"summary:{payload.run_id.hex}"


async def test_each_execution_gets_new_run_id_and_keeps_request_id(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    await service.run_summary_task({"job_id": "job-1", "job_try": 1}, CONV_ID.hex)
    _setup_success()
    await service.run_summary_task({"job_id": "job-1", "job_try": 2}, CONV_ID.hex)

    first, second = _WORKER["audits"]
    assert first.run_id != second.run_id
    assert first.request_id == second.request_id == "job-1"
    assert (first.attempt, second.attempt) == (1, 2)


async def test_commit_rejected_writes_audit_and_usage(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["commit"] = False

    result = await service.run_summary_task({"job_id": "job-1", "job_try": 1}, CONV_ID.hex)

    assert result == {"ok": False, "skipped": "lease_lost"}
    assert _WORKER["usages"][0]["status"] == 1  # LLM 全部成功，token 已消耗
    payload = _WORKER["audits"][0]
    assert payload.status == SummaryAuditStatus.FAILED
    assert payload.error_code == SummaryAuditErrorCode.COMMIT_REJECTED
    assert payload.will_retry is False
    assert payload.version_after is None
    assert payload.covered_through_message_id is None
    assert payload.usage_record_id == _WORKER["usage_return"]


async def test_llm_error_retry_records_partial_usage(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryLlmError(0, "x")
    _WORKER["partial_usage"] = SummaryUsage(input_tokens=1, output_tokens=2, total_tokens=3)
    _WORKER["partial_completed"] = 1

    with pytest.raises(Retry):
        await service.run_summary_task({"job_id": "job-1", "job_try": 1}, CONV_ID.hex)

    assert "mark_failed" not in _WORKER["calls"]
    assert _WORKER["usages"][0]["status"] == 0
    assert _WORKER["usages"][0]["total_tokens"] == 3
    payload = _WORKER["audits"][0]
    assert payload.status == SummaryAuditStatus.FAILED
    assert payload.error_code == SummaryAuditErrorCode.LLM_ERROR
    assert payload.will_retry is True
    assert payload.completed_batch_count == 1
    assert payload.total_tokens == 3
    assert payload.usage_record_id == _WORKER["usage_return"]


async def test_llm_error_final_marks_failed_and_stops_retry(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryLlmError(0, "x")
    _WORKER["partial_usage"] = SummaryUsage(total_tokens=3)

    result = await service.run_summary_task({"job_id": "job-1", "job_try": 2}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "llm_error"}
    assert "mark_failed" in _WORKER["calls"]
    assert _WORKER["audits"][0].will_retry is False


async def test_output_invalid_records_partial_usage(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryOutputInvalidError("structure")
    _WORKER["partial_usage"] = SummaryUsage(input_tokens=1, output_tokens=2, total_tokens=3)
    _WORKER["partial_completed"] = 0

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "structure"}
    assert _WORKER["usages"][0]["status"] == 0
    assert _WORKER["usages"][0]["total_tokens"] == 3
    payload = _WORKER["audits"][0]
    assert payload.error_code == SummaryAuditErrorCode.OUTPUT_INVALID
    assert payload.will_retry is False
    assert payload.completed_batch_count == 0


async def test_config_error_writes_no_usage(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryConfigError(SummaryConfigReason.INVALID_BUDGET, "x")

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "invalid_budget"}
    assert _WORKER["usages"] == []
    payload = _WORKER["audits"][0]
    assert payload.error_code == SummaryAuditErrorCode.CONFIG_ERROR
    assert payload.will_retry is False


async def test_missing_job_try_is_not_retried(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryLlmError(0, "x")

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "llm_error"}
    assert _WORKER["audits"][0].will_retry is False
    assert "mark_failed" in _WORKER["calls"]


async def test_audit_failure_does_not_block_retry(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryLlmError(0, "x")
    _WORKER["audit_error"] = RuntimeError("audit down")

    with pytest.raises(Retry):
        await service.run_summary_task({"job_try": 1}, CONV_ID.hex)


async def test_usage_failure_does_not_mask_original_error(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SummaryLlmError(0, "x")
    _WORKER["partial_usage"] = SummaryUsage(total_tokens=3)
    _WORKER["usage_error"] = RuntimeError("usage down")

    with pytest.raises(Retry):
        await service.run_summary_task({"job_try": 1}, CONV_ID.hex)

    assert _WORKER["audits"][0].error_code == SummaryAuditErrorCode.LLM_ERROR


async def test_usage_write_failure_does_not_block_commit(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["usage_return"] = None  # 写入器失败时返回 None

    result = await service.run_summary_task({}, CONV_ID.hex)

    assert result["ok"] is True
    assert "commit_summary" in _WORKER["calls"]
    payload = _WORKER["audits"][0]
    assert payload.usage_record_id is None
    assert payload.total_tokens == 10


async def test_mark_failed_rejection_does_not_block_audit(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = RuntimeError("boom")
    _WORKER["mark_failed"] = False

    result = await service.run_summary_task({"job_try": 2}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "RuntimeError"}
    assert _WORKER["audits"][0].error_code == SummaryAuditErrorCode.INTERNAL_ERROR
    assert _WORKER["audits"][0].will_retry is False


async def test_cancelled_generation_writes_usage_without_audit(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["cancel"] = True
    _WORKER["partial_usage"] = SummaryUsage(total_tokens=3)
    _WORKER["partial_completed"] = 1

    with pytest.raises(asyncio.CancelledError):
        await service.run_summary_task({"job_try": 1}, CONV_ID.hex)

    assert _WORKER["usages"][0]["status"] == 0
    assert _WORKER["usages"][0]["total_tokens"] == 3
    assert _WORKER["audits"] == []
    assert "commit_summary" not in _WORKER["calls"]
    assert "mark_failed" not in _WORKER["calls"]


async def test_system_exit_is_not_handled_as_business_failure(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = SystemExit(2)

    with pytest.raises(SystemExit):
        await service.run_summary_task({}, CONV_ID.hex)

    assert _WORKER["usages"] == []
    assert _WORKER["audits"] == []


def test_safe_error_text_keeps_known_reason_and_hides_unknown_message() -> None:
    assert (
        service._safe_error_text(SummaryInputError("cursor_not_found"))
        == "SummaryInputError: cursor_not_found"
    )
    assert (
        service._safe_error_text(SummaryLlmError(0, "TimeoutError"))
        == "SummaryLlmError: batch 0: TimeoutError"
    )
    assert service._safe_error_text(RuntimeError("SECRET SUMMARY BODY")) == "RuntimeError"


async def test_unexpected_error_does_not_persist_exception_message(monkeypatch) -> None:
    _patch_worker(monkeypatch)
    _setup_success()
    _WORKER["generate_error"] = RuntimeError("SECRET SUMMARY BODY")

    result = await service.run_summary_task({"job_try": 2}, CONV_ID.hex)

    assert result == {"ok": False, "reason": "RuntimeError"}
    audit = _WORKER["audits"][0]
    assert audit.error_code == SummaryAuditErrorCode.INTERNAL_ERROR
    assert audit.error_msg == "RuntimeError"
    assert _WORKER["mark_failed_kwargs"]["error"] == "RuntimeError"
