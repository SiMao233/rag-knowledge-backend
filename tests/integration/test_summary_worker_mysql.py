"""阶段 5.4：摘要 Worker 的真实 MySQL 集成测试（opt-in）。

安全门控（缺一不可，否则拒绝执行）：
- ``SUMMARY_IT_ENABLED=1``；
- ``DB_HOST / DB_PORT / DB_NAME`` 必须在环境变量中显式设置（不得回落到 .env）；
- ``SUMMARY_IT_ALLOWED_DB`` 包含当前 ``db_name``；
- ``SUMMARY_IT_DB_HOST`` / ``SUMMARY_IT_DB_PORT`` 与当前连接配置完全一致；
- ``APP_ENV`` 不得为 ``production``；
- 真实 ``AsyncSessionLocal`` 可执行 ``SELECT 1``。

运行前请把 ``DB_HOST / DB_PORT / DB_NAME`` 指向**独立测试库**，并让
``SUMMARY_IT_*`` 与之一致；不要使用生产连接：

    DB_HOST=127.0.0.1 DB_PORT=3306 DB_NAME=business_backend_test \
    SUMMARY_IT_ENABLED=1 SUMMARY_IT_ALLOWED_DB=business_backend_test \
    SUMMARY_IT_DB_HOST=127.0.0.1 SUMMARY_IT_DB_PORT=3306 \
    uv run pytest tests/integration/test_summary_worker_mysql.py -q
"""

import asyncio
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, inspect, select, text

from app.core.config import get_settings
from app.core.database import AsyncSessionLocal, engine
from app.modules.agent.management.model import Agent
from app.modules.ai.model import AiConversation, AiMessage
from app.modules.ai.summarization import service
from app.modules.ai.summarization.model import (
    AiConversationSummary,
    AiSummaryAudit,
    SummaryRequestOutcome,
    SummaryStatus,
)
from app.modules.ai.summarization.prompts import REQUIRED_SECTIONS
from app.modules.ai.summarization.repository import (
    ConversationSummaryRepository,
    utcnow,
)
from app.modules.usage.model import AiUsageRecord


def _env_text(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _enabled(name: str) -> bool:
    return _env_text(name).lower() in {"1", "true", "yes", "on"}


pytestmark = pytest.mark.skipif(
    not _enabled("SUMMARY_IT_ENABLED"),
    reason="摘要 MySQL 集成用例未启用：需 SUMMARY_IT_ENABLED=1",
)

VALID_SUMMARY = "\n".join(f"## {section}\n- 内容" for section in REQUIRED_SECTIONS)


class _FakeSummaryLlm:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(content=VALID_SUMMARY, usage_metadata=None)


class _FailSecondBatchLlm:
    """第一批成功、第二批抛错，用于验证部分批次用量。"""

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("boom")
        return SimpleNamespace(content=VALID_SUMMARY, usage_metadata=None)


async def _fake_resolve(db, conv_id, settings):
    return service._ModelSpec(
        code="summary-it-model",
        context_window=8192,
        api_key=None,
        base_url=None,
        default_headers=None,
    )


@pytest.fixture
async def summary_it_db_guard() -> None:
    allowed = [item.strip() for item in _env_text("SUMMARY_IT_ALLOWED_DB").split(",") if item.strip()]
    host = _env_text("SUMMARY_IT_DB_HOST")
    port_text = _env_text("SUMMARY_IT_DB_PORT")

    if not allowed:
        pytest.exit(
            "SUMMARY_IT_ALLOWED_DB 未配置，拒绝执行会读写数据库的摘要集成测试",
            returncode=2,
        )
    if not host or not port_text:
        pytest.exit(
            "SUMMARY_IT_DB_HOST / SUMMARY_IT_DB_PORT 未配置，无法确认测试库连接目标",
            returncode=2,
        )
    try:
        port = int(port_text)
    except ValueError:
        pytest.exit(f"SUMMARY_IT_DB_PORT 非法：{port_text!r}", returncode=2)

    settings = get_settings()
    if settings.app_env == "production":
        pytest.exit("APP_ENV=production，拒绝在集成测试中使用生产配置", returncode=2)

    # 必须显式覆盖 DB_*，避免只开开关就回落到 .env 里的（可能是生产/共享）连接
    missing = [name for name in ("DB_HOST", "DB_PORT", "DB_NAME") if not _env_text(name)]
    if missing:
        pytest.exit(
            f"必须显式设置 {'/'.join(missing)} 指向独立测试库，拒绝使用 .env 中的连接配置",
            returncode=2,
        )

    if settings.db_name not in allowed:
        pytest.exit(
            f"当前数据库 {settings.db_name!r} 不在 SUMMARY_IT_ALLOWED_DB {allowed} 内",
            returncode=2,
        )
    if settings.db_host != host or settings.db_port != port:
        pytest.exit(
            f"当前连接目标与 SUMMARY_IT_DB_HOST/PORT 不一致：{settings.db_host}:{settings.db_port} != {host}:{port}",
            returncode=2,
        )

    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - 连接/权限/网络问题都视为配置错误
        pytest.exit(f"测试数据库连接失败（{settings.db_name}）：{exc!r}", returncode=2)


@pytest.fixture
async def summary_it_seed(summary_it_db_guard):
    """创建临时 Agent + Conversation + N 对消息；结束后按序清理。"""
    created: list[tuple[UUID, UUID]] = []

    async def _seed(pair_count: int = 2) -> tuple[UUID, list[AiMessage]]:
        token = uuid4().hex[:8]
        async with AsyncSessionLocal() as db:
            agent = Agent(
                name=f"summary-it-{token}",
                code=f"summary-it-{token}",
                description="摘要 MySQL 集成测试临时 Agent",
            )
            db.add(agent)
            await db.flush()

            conversation = AiConversation(agent_id=agent.id, title="summary-it", status="active")
            db.add(conversation)
            await db.flush()

            base = datetime.now(UTC)
            messages: list[AiMessage] = []
            for index in range(pair_count):
                user = AiMessage(
                    conversation_id=conversation.id,
                    role="user",
                    content=f"u{index}",
                    create_time=base + timedelta(milliseconds=index * 2),
                )
                assistant = AiMessage(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=f"a{index}",
                    create_time=base + timedelta(milliseconds=index * 2 + 1),
                )
                db.add_all([user, assistant])
                messages.extend([user, assistant])

            await db.commit()
            created.append((conversation.id, agent.id))
            return conversation.id, messages

    yield _seed

    async with AsyncSessionLocal() as db:
        for conversation_id, agent_id in created:
            # 审计/用量均无外键，级联删不到，必须先按会话显式清理
            await db.execute(delete(AiSummaryAudit).where(AiSummaryAudit.conversation_id == conversation_id))
            await db.execute(delete(AiUsageRecord).where(AiUsageRecord.conversation_id == conversation_id))
            await db.execute(delete(AiConversation).where(AiConversation.id == conversation_id))
            await db.execute(delete(Agent).where(Agent.id == agent_id))
        await db.commit()
    await engine.dispose()


@pytest.fixture
def summary_it_runtime(monkeypatch):
    """固定模型/LLM 与入队；摘要生成仍走真实 generate_summary。"""
    monkeypatch.setattr(service, "_resolve_model", _fake_resolve)
    monkeypatch.setattr(service, "build_summary_llm", lambda *args, **kwargs: _FakeSummaryLlm())

    from app.tasks import worker

    enqueued: list[tuple[str, tuple]] = []

    async def _enqueue(name, *args):
        enqueued.append((name, args))

    monkeypatch.setattr(worker, "enqueue_job", _enqueue)

    settings = get_settings()
    monkeypatch.setattr(settings, "ai_summary_enabled", True)
    monkeypatch.setattr(settings, "ai_summary_max_batches_per_run", 2)
    monkeypatch.setattr(settings, "ai_summary_batch_max_turns", 5)
    return enqueued


async def _prepare_summary(conversation_id: UUID, target: UUID):
    async with AsyncSessionLocal() as db:
        repo = ConversationSummaryRepository(db)
        await repo.get_or_create(conversation_id)
        outcome = await repo.request(conversation_id, target_message_id=target)
        await db.commit()
        return outcome


async def _read_summary(conversation_id: UUID) -> AiConversationSummary:
    async with AsyncSessionLocal() as db:
        record = await ConversationSummaryRepository(db).get_by_conversation(conversation_id)
        assert record is not None
        return record


async def _read_audits(conversation_id: UUID) -> list[AiSummaryAudit]:
    async with AsyncSessionLocal() as db:
        rows = await db.execute(
            select(AiSummaryAudit)
            .where(AiSummaryAudit.conversation_id == conversation_id)
            .order_by(AiSummaryAudit.started_at.asc())
        )
        return list(rows.scalars().all())


async def _read_summary_usages(conversation_id: UUID) -> list[AiUsageRecord]:
    async with AsyncSessionLocal() as db:
        rows = await db.execute(
            select(AiUsageRecord)
            .where(
                AiUsageRecord.conversation_id == conversation_id,
                AiUsageRecord.call_type == "summary",
            )
            .order_by(AiUsageRecord.create_time.asc())
        )
        return list(rows.scalars().all())


async def test_large_backlog_commits_incremental_prefixes(summary_it_seed, summary_it_runtime) -> None:
    conversation_id, messages = await summary_it_seed(30)
    target = messages[55].id
    assert await _prepare_summary(conversation_id, target) is SummaryRequestOutcome.REQUESTED

    first = await service.run_summary_task({"job_id": "it-1"}, conversation_id.hex)
    assert first["ok"] is True
    record = await _read_summary(conversation_id)
    assert record.covered_through_message_id == messages[19].id
    assert record.covered_message_count == 20
    assert record.status == SummaryStatus.PENDING.value

    second = await service.run_summary_task({"job_id": "it-2"}, conversation_id.hex)
    assert second["ok"] is True
    record = await _read_summary(conversation_id)
    assert record.covered_through_message_id == messages[39].id
    assert record.covered_message_count == 40
    assert record.status == SummaryStatus.PENDING.value

    third = await service.run_summary_task({"job_id": "it-3"}, conversation_id.hex)
    assert third["ok"] is True
    record = await _read_summary(conversation_id)
    assert record.status == SummaryStatus.IDLE.value
    assert record.covered_through_message_id == target
    assert record.covered_message_count == 56
    assert record.summary_version == 3
    assert len(summary_it_runtime) == 2

    audits = await _read_audits(conversation_id)
    usages = await _read_summary_usages(conversation_id)
    assert len(audits) == len(usages) == 3
    assert all(audit.status == "success" for audit in audits)
    assert all(audit.will_retry is False for audit in audits)
    assert len({audit.run_id for audit in audits}) == 3
    assert all(usage.status == 1 for usage in usages)
    usage_ids = {usage.id for usage in usages}
    assert all(audit.usage_record_id in usage_ids for audit in audits)
    usage_request_ids = {usage.request_id for usage in usages}
    assert usage_request_ids == {f"summary:{audit.run_id.hex}" for audit in audits}


async def test_concurrent_lease_acquire_only_one_wins(summary_it_seed, summary_it_runtime) -> None:
    conversation_id, messages = await summary_it_seed(2)
    await _prepare_summary(conversation_id, messages[-1].id)
    version = 0
    now = utcnow()

    async def _acquire(owner: str):
        async with AsyncSessionLocal() as db:
            acquired = await ConversationSummaryRepository(db).acquire_lease(
                conversation_id,
                owner=owner,
                expected_version=version,
                now=now,
                lease_seconds=330,
            )
            if acquired:
                await db.commit()
            else:
                await db.rollback()
            return owner, acquired

    results = await asyncio.gather(_acquire("A"), _acquire("B"))
    winners = [owner for owner, acquired in results if acquired]
    assert len(winners) == 1
    winner = winners[0]
    loser = "B" if winner == "A" else "A"

    async with AsyncSessionLocal() as db:
        renewed = await ConversationSummaryRepository(db).renew_lease(
            conversation_id, owner=winner, now=now, lease_seconds=330
        )
        await db.commit()
    assert renewed is True

    async with AsyncSessionLocal() as db:
        renewed = await ConversationSummaryRepository(db).renew_lease(
            conversation_id, owner=loser, now=now, lease_seconds=330
        )
        await db.commit()
    assert renewed is False

    takeover = now + timedelta(seconds=400)
    async with AsyncSessionLocal() as db:
        acquired = await ConversationSummaryRepository(db).acquire_lease(
            conversation_id,
            owner="C",
            expected_version=version,
            now=takeover,
            lease_seconds=330,
        )
        await db.commit()
    assert acquired is True

    async with AsyncSessionLocal() as db:
        renewed = await ConversationSummaryRepository(db).renew_lease(
            conversation_id, owner=winner, now=takeover, lease_seconds=330
        )
        await db.commit()
    assert renewed is False


async def test_recover_stale_recovers_expired_and_skips_active(summary_it_seed, summary_it_runtime) -> None:
    now = utcnow()
    seeded = [await summary_it_seed(1) for _ in range(5)]
    expired_with_target, messages0 = seeded[0][0], seeded[0][1]
    expired_without_target = seeded[1][0]
    active = seeded[2][0]
    old_pending, messages3 = seeded[3][0], seeded[3][1]
    new_pending = seeded[4][0]

    async with AsyncSessionLocal() as db:
        db.add_all(
            [
                AiConversationSummary(
                    conversation_id=expired_with_target,
                    status=SummaryStatus.RUNNING.value,
                    requested_through_message_id=messages0[-1].id,
                    lease_owner="A",
                    lease_expires_at=now - timedelta(seconds=10),
                    update_time=now - timedelta(minutes=30),
                ),
                AiConversationSummary(
                    conversation_id=expired_without_target,
                    status=SummaryStatus.RUNNING.value,
                    lease_owner="A",
                    lease_expires_at=now - timedelta(seconds=10),
                    update_time=now - timedelta(minutes=20),
                ),
                AiConversationSummary(
                    conversation_id=active,
                    status=SummaryStatus.RUNNING.value,
                    requested_through_message_id=uuid4(),
                    lease_owner="active",
                    lease_expires_at=now + timedelta(minutes=5),
                    update_time=now,
                ),
                AiConversationSummary(
                    conversation_id=old_pending,
                    status=SummaryStatus.PENDING.value,
                    requested_through_message_id=messages3[-1].id,
                    update_time=now - timedelta(minutes=30),
                ),
                AiConversationSummary(
                    conversation_id=new_pending,
                    status=SummaryStatus.PENDING.value,
                    requested_through_message_id=uuid4(),
                    update_time=now,
                ),
            ]
        )
        await db.commit()

    recovered = await service.recover_stale_summaries()
    assert recovered == 2
    enqueued = {args[0] for _name, args in summary_it_runtime}
    assert enqueued == {expired_with_target.hex, old_pending.hex}

    async with AsyncSessionLocal() as db:
        rows = {
            row.conversation_id: row
            for row in (
                await db.execute(
                    select(AiConversationSummary).where(
                        AiConversationSummary.conversation_id.in_(
                            [
                                expired_with_target,
                                expired_without_target,
                                active,
                                old_pending,
                                new_pending,
                            ]
                        )
                    )
                )
            )
            .scalars()
            .all()
        }

    assert rows[expired_with_target].status == SummaryStatus.PENDING.value
    assert rows[expired_with_target].lease_owner is None
    assert rows[expired_with_target].lease_expires_at is None
    assert rows[expired_with_target].last_error == "lease_expired"

    assert rows[expired_without_target].status == SummaryStatus.FAILED.value
    assert rows[expired_without_target].lease_owner is None

    assert rows[active].status == SummaryStatus.RUNNING.value
    assert rows[active].lease_owner == "active"

    assert rows[old_pending].status == SummaryStatus.PENDING.value
    assert rows[new_pending].status == SummaryStatus.PENDING.value


async def test_old_worker_cannot_overwrite_after_takeover(summary_it_seed, summary_it_runtime) -> None:
    conversation_id, messages = await summary_it_seed(2)
    target = messages[-1].id
    await _prepare_summary(conversation_id, target)
    t0 = utcnow()

    async with AsyncSessionLocal() as db:
        acquired = await ConversationSummaryRepository(db).acquire_lease(
            conversation_id,
            owner="A",
            expected_version=0,
            now=t0,
            lease_seconds=330,
        )
        assert acquired is True
        await db.commit()

    takeover = t0 + timedelta(seconds=400)
    async with AsyncSessionLocal() as db:
        acquired = await ConversationSummaryRepository(db).acquire_lease(
            conversation_id,
            owner="B",
            expected_version=0,
            now=takeover,
            lease_seconds=330,
        )
        assert acquired is True
        await db.commit()

    async with AsyncSessionLocal() as db:
        committed = await ConversationSummaryRepository(db).commit_summary(
            conversation_id,
            owner="B",
            expected_version=0,
            summary_content="B summary",
            covered_through_message_id=target,
            covered_message_count=4,
            summary_token_count=10,
            now=takeover,
        )
        assert committed is True
        await db.commit()

    async with AsyncSessionLocal() as db:
        rejected_commit = await ConversationSummaryRepository(db).commit_summary(
            conversation_id,
            owner="A",
            expected_version=0,
            summary_content="A stale",
            covered_through_message_id=messages[1].id,
            covered_message_count=2,
            summary_token_count=5,
            now=takeover + timedelta(seconds=1),
        )
        rejected_failed = await ConversationSummaryRepository(db).mark_failed(
            conversation_id,
            owner="A",
            expected_version=0,
            error="stale worker",
            now=takeover + timedelta(seconds=1),
        )
        await db.rollback()

    assert rejected_commit is False
    assert rejected_failed is False

    record = await _read_summary(conversation_id)
    assert record.summary_content == "B summary"
    assert record.summary_version == 1
    assert record.covered_through_message_id == target
    assert record.covered_message_count == 4
    assert record.status == SummaryStatus.IDLE.value


async def test_concurrent_request_keeps_newest_target(summary_it_seed, summary_it_runtime) -> None:
    conversation_id, messages = await summary_it_seed(3)
    older = messages[1].id
    newer = messages[3].id

    async with AsyncSessionLocal() as db:
        await ConversationSummaryRepository(db).get_or_create(conversation_id)
        await db.commit()

    async def _request(target: UUID):
        async with AsyncSessionLocal() as db:
            outcome = await ConversationSummaryRepository(db).request(conversation_id, target_message_id=target)
            await db.commit()
            return outcome

    outcomes = await asyncio.gather(_request(older), _request(newer))

    record = await _read_summary(conversation_id)
    assert record.requested_through_message_id == newer
    assert record.summary_version == 0
    assert SummaryRequestOutcome.REQUESTED in outcomes


async def test_duplicate_execution_advances_once(summary_it_seed, summary_it_runtime) -> None:
    conversation_id, messages = await summary_it_seed(2)
    target = messages[-1].id
    await _prepare_summary(conversation_id, target)

    results = await asyncio.gather(
        service.run_summary_task({"job_id": "dup-a"}, conversation_id.hex),
        service.run_summary_task({"job_id": "dup-b"}, conversation_id.hex),
    )

    record = await _read_summary(conversation_id)
    assert record.status == SummaryStatus.IDLE.value
    assert record.summary_version == 1
    assert record.covered_through_message_id == target
    assert record.covered_message_count == 4
    assert record.summary_content == VALID_SUMMARY
    assert sum(1 for result in results if result.get("ok") and "skipped" not in result) == 1
    assert summary_it_runtime == []

    third = await service.run_summary_task({"job_id": "dup-c"}, conversation_id.hex)
    assert third == {"ok": True, "skipped": "not_pending"}
    record = await _read_summary(conversation_id)
    assert record.summary_version == 1


async def test_duplicate_enqueue_is_idempotent(summary_it_seed, summary_it_runtime) -> None:
    from app.tasks import worker

    conversation_id, messages = await summary_it_seed(2)
    target = messages[-1].id
    await _prepare_summary(conversation_id, target)

    # 模拟同一会话重复入队（不传固定 job_id）；两条任务都由队列投递
    await worker.enqueue_job("summarize_conversation", conversation_id.hex)
    await worker.enqueue_job("summarize_conversation", conversation_id.hex)
    assert len(summary_it_runtime) == 2
    assert all(name == "summarize_conversation" for name, _ in summary_it_runtime)
    assert all(len(args) == 1 for _name, args in summary_it_runtime)

    results = await asyncio.gather(
        service.run_summary_task({"job_id": "q-1"}, conversation_id.hex),
        service.run_summary_task({"job_id": "q-2"}, conversation_id.hex),
    )

    record = await _read_summary(conversation_id)
    assert record.status == SummaryStatus.IDLE.value
    assert record.summary_version == 1
    assert record.covered_through_message_id == target
    assert record.covered_message_count == 4
    assert sum(1 for result in results if result.get("ok") and "skipped" not in result) == 1


# ---- 阶段 5.6：审计表结构与部分批次用量 ----


async def test_summary_audit_schema_shape() -> None:
    def _inspect(sync_conn) -> dict:
        inspector = inspect(sync_conn)
        return {
            "indexes": {item["name"] for item in inspector.get_indexes("ai_summary_audit")},
            "unique": {item["name"] for item in inspector.get_unique_constraints("ai_summary_audit")},
            "fks": inspector.get_foreign_keys("ai_summary_audit"),
        }

    async with engine.connect() as conn:
        shape = await conn.run_sync(_inspect)

    assert "ix_ai_summary_audit_request_id" in shape["indexes"]
    assert "ix_ai_summary_audit_conversation_id" in shape["indexes"]
    assert "uq_ai_summary_audit_run_id" in shape["unique"]
    assert shape["fks"] == []


async def test_partial_batch_failure_writes_partial_usage_and_keeps_cursor(
    summary_it_seed, summary_it_runtime, monkeypatch
) -> None:
    conversation_id, messages = await summary_it_seed(10)
    assert await _prepare_summary(conversation_id, messages[-1].id) is SummaryRequestOutcome.REQUESTED
    monkeypatch.setattr(service, "build_summary_llm", lambda *args, **kwargs: _FailSecondBatchLlm())

    result = await service.run_summary_task({"job_id": "it-partial"}, conversation_id.hex)

    assert result == {"ok": False, "reason": "llm_error"}
    record = await _read_summary(conversation_id)
    assert record.covered_through_message_id is None
    assert record.covered_message_count == 0
    assert record.status == SummaryStatus.FAILED.value

    audits = await _read_audits(conversation_id)
    usages = await _read_summary_usages(conversation_id)
    assert len(audits) == len(usages) == 1
    assert usages[0].status == 0
    assert usages[0].total_tokens > 0
    assert audits[0].error_code == "LLM_ERROR"
    assert audits[0].completed_batch_count == 1
    assert audits[0].planned_batch_count == 2
    # 缺少 job_try：安全降级为不重试
    assert audits[0].will_retry is False
    assert audits[0].usage_record_id == usages[0].id
