"""Conversation Summary Worker：取租约、加载增量消息、解析模型、生成并原子提交。

5.4：单次最多处理 ``ai_summary_max_batches_per_run`` 个批次，提交到最后一个
已处理 assistant 的边界；剩余目标保持 PENDING 续跑。批次间续租，续租失败立即
中止；遗留 RUNNING / 丢失入队的 PENDING 由巡检 cron 恢复。

消息加载始终有界（``load_limit``）；窗口内没有完整 Turn 时明确失败，不做无界
回退或全量扫描。
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from anyio import CancelScope, get_cancelled_exc_class
from arq import Retry
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.enums import UsageCallType
from app.core.config import Settings, get_settings
from app.core.database import AsyncSessionLocal
from app.modules.agent.management.repository import AgentRepository
from app.modules.agent.model.repository import ModelInstanceRepository
from app.modules.ai.chat.context.policy import resolve_context_policy
from app.modules.ai.model import AiMessage
from app.modules.ai.repository import ConversationRepository, MessageRepository
from app.modules.ai.summarization.audit import (
    SummaryAuditPayload,
    record_summary_audit,
    record_summary_usage,
)
from app.modules.ai.summarization.generator import (
    SummaryBudgetError,
    SummaryConfigError,
    SummaryConfigReason,
    SummaryInputError,
    SummaryLlmError,
    SummaryOutputInvalidError,
    SummaryUsage,
    SummaryUsageMeter,
    build_summary_llm,
    generate_summary,
    plan_summary_batches,
    resolve_summary_budget,
)
from app.modules.ai.summarization.model import (
    SummaryAuditErrorCode,
    SummaryAuditStatus,
    SummaryStatus,
)
from app.modules.ai.summarization.prompts import SummaryMessage, SummaryStep, Turn
from app.modules.ai.summarization.repository import (
    ConversationSummaryRepository,
    utcnow,
)
from app.modules.ai.summarization.trigger import pair_complete_turns

# 每轮消息最多占 2 条；再乘 2 的余量容忍 pending user / 孤立 assistant
_LOAD_MESSAGES_PER_TURN = 4
# 单轮巡检最多处理的摘要行数
_RECOVER_BATCH = 100


class SummaryLeaseLostError(Exception):
    """批次间续租失败：立即中止，不重试、不标记失败。"""


@dataclass(frozen=True, slots=True)
class _ModelSpec:
    code: str
    context_window: int
    api_key: str | None
    base_url: str | None
    default_headers: dict[str, str] | None
    # 用量维度快照（默认 None，保持既有 fake/测试兼容）
    user_id: UUID | None = None
    agent_id: UUID | None = None
    agent_name: str | None = None
    organization_id: UUID | None = None
    model_instance_id: UUID | None = None
    provider_id: UUID | None = None
    provider_code: str | None = None
    input_price: Decimal | None = None
    output_price: Decimal | None = None


@dataclass(slots=True)
class _RunState:
    version: int | None = None
    run_id: UUID = field(default_factory=uuid4)
    request_id: str | None = None
    attempt: int = 1
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_perf: float = field(default_factory=time.perf_counter)
    version_after: int | None = None
    model_spec: _ModelSpec | None = None
    cursor: UUID | None = None
    covered_delta: int | None = None
    covered_total: int | None = None
    summary_token_count: int | None = None
    planned_batch_count: int | None = None
    completed_batch_count: int = 0
    usage: SummaryUsage | None = None
    usage_record_id: UUID | None = None
    generation_latency_ms: int | None = None


def _retry_plan(ctx: dict, max_tries: int, *, retryable: bool) -> tuple[int, bool]:
    """统一重试判断：审计 will_retry 与是否抛 Retry 共用同一结果。

    缺少/非法 job_try 时按最终失败处理（禁止默认无限重试）。
    """
    raw = ctx.get("job_try")
    try:
        attempt = int(raw)
    except (TypeError, ValueError):
        return 1, False
    if attempt < 1:
        return 1, False
    return attempt, retryable and attempt < max_tries


def _reason_of(exc: Exception) -> str:
    if isinstance(exc, SummaryConfigError):
        return exc.reason.value
    if isinstance(exc, (SummaryInputError, SummaryOutputInvalidError)):
        return exc.reason
    return type(exc).__name__


_SAFE_ERROR_TYPES = (
    SummaryConfigError,
    SummaryBudgetError,
    SummaryInputError,
    SummaryOutputInvalidError,
    SummaryLlmError,
    SummaryLeaseLostError,
)


def _safe_error_text(exc: Exception) -> str:
    """失败原因只允许携带已知安全信息；未知异常只留类型名。

    SQLAlchemy 的异常文本会把绑定参数（可能含摘要正文）拼进 str(exc)，
    因此未知异常绝不能直接写入审计/失败原因。
    """
    if isinstance(exc, _SAFE_ERROR_TYPES):
        return f"{type(exc).__name__}: {exc}"
    return type(exc).__name__


def _audit_error_code(exc: Exception) -> str:
    """异常 → 审计错误码；ConfigError 是 BudgetError 子类，必须先判断。"""
    if isinstance(exc, SummaryConfigError):
        return SummaryAuditErrorCode.CONFIG_ERROR
    if isinstance(exc, SummaryBudgetError):
        return SummaryAuditErrorCode.BUDGET_ERROR
    if isinstance(exc, SummaryInputError):
        return SummaryAuditErrorCode.INPUT_ERROR
    if isinstance(exc, SummaryOutputInvalidError):
        return SummaryAuditErrorCode.OUTPUT_INVALID
    if isinstance(exc, SummaryLlmError):
        return SummaryAuditErrorCode.LLM_ERROR
    return SummaryAuditErrorCode.INTERNAL_ERROR


def _usage_kwargs(conv_id: UUID, state: _RunState, *, status: int) -> dict[str, Any]:
    """摘要用量写入字段；usage.request_id 承载 run_id，便于反查孤立记录。"""
    spec = state.model_spec
    usage = state.usage or SummaryUsage()
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "user_id": spec.user_id if spec else None,
        "agent_id": spec.agent_id if spec else None,
        "agent_name": spec.agent_name if spec else None,
        "organization_id": spec.organization_id if spec else None,
        "model_instance_id": spec.model_instance_id if spec else None,
        "provider_id": spec.provider_id if spec else None,
        "provider_code": spec.provider_code if spec else None,
        "model_code": spec.code if spec else None,
        "conversation_id": conv_id,
        "message_id": None,
        "input_price": spec.input_price if spec else None,
        "output_price": spec.output_price if spec else None,
        "call_type": UsageCallType.SUMMARY.value,
        "latency_ms": state.generation_latency_ms,
        "status": status,
        "request_id": f"summary:{state.run_id.hex}",
    }


async def _write_audit(
    conv_id: UUID,
    state: _RunState,
    *,
    status: str,
    will_retry: bool,
    error_code: str | None = None,
    error_msg: str | None = None,
) -> None:
    """写一条终态审计；失败/取消只记日志，绝不改变主流程或掩盖原始异常。"""
    spec = state.model_spec
    usage = state.usage or SummaryUsage()
    payload = SummaryAuditPayload(
        run_id=state.run_id,
        conversation_id=conv_id,
        status=status,
        started_at=state.started_at,
        will_retry=will_retry,
        attempt=state.attempt,
        request_id=state.request_id,
        usage_record_id=state.usage_record_id,
        error_code=error_code,
        error_msg=(error_msg or "")[:1000] or None,
        version_before=state.version,
        version_after=state.version_after,
        covered_through_message_id=state.cursor,
        covered_message_count=state.covered_delta,
        total_covered_message_count=state.covered_total,
        summary_token_count=state.summary_token_count,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        degraded=usage.estimated,
        planned_batch_count=state.planned_batch_count,
        completed_batch_count=state.completed_batch_count,
        latency_ms=round((time.perf_counter() - state.started_perf) * 1000),
        generation_latency_ms=state.generation_latency_ms,
        model_instance_id=spec.model_instance_id if spec else None,
        model_code=spec.code if spec else None,
        provider_id=spec.provider_id if spec else None,
        provider_code=spec.provider_code if spec else None,
    )
    try:
        await record_summary_audit(payload)
    except get_cancelled_exc_class():
        logger.bind(
            event="ai_summary.audit_cancelled",
            conversation_id=conv_id,
            run_id=state.run_id,
        ).warning("摘要审计写入被取消 conversation={}", conv_id)
    except Exception:  # noqa: BLE001 - 审计旁路，失败只记日志
        logger.bind(
            event="ai_summary.audit_failed",
            conversation_id=conv_id,
            run_id=state.run_id,
        ).exception("摘要审计写入失败 conversation={}", conv_id)


async def _persist_partial_usage_safely(conv_id: UUID, state: _RunState) -> None:
    """异常/取消路径下尽力写入已消耗用量；自身绝不抛出、不覆盖原始异常。"""
    usage = state.usage
    if usage is None or usage.total_tokens <= 0:
        return
    try:
        state.usage_record_id = await record_summary_usage(**_usage_kwargs(conv_id, state, status=0))
    except get_cancelled_exc_class():
        logger.bind(
            event="ai_summary.usage_cancelled",
            conversation_id=conv_id,
            run_id=state.run_id,
        ).warning("摘要部分用量写入被取消 conversation={}", conv_id)
    except Exception:  # noqa: BLE001 - 用量旁路，失败只记日志
        logger.bind(
            event="ai_summary.usage_failed",
            conversation_id=conv_id,
            run_id=state.run_id,
        ).exception("摘要部分用量写入失败 conversation={}", conv_id)


async def _resolve_model(db: AsyncSession, conv_id: UUID, settings: Settings) -> _ModelSpec:
    """按会话重新解析模型；窗口复用 Chat 的 resolve_context_policy。"""
    conversation = await ConversationRepository(db).get_by_id(conv_id)
    if conversation is None:
        raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "conversation not found")
    agent = await AgentRepository(db).get_by_id(conversation.agent_id)
    if agent is None:
        raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "agent not found")

    model_code = settings.ai_default_model
    context_window: int | None = None
    api_key: str | None = None
    base_url: str | None = None
    instance = None
    provider = None

    if agent.model_id is not None:
        instance = await ModelInstanceRepository(db).get_by_id(agent.model_id)
        if instance is None:
            raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "model instance not found")
        if instance.status != 1:
            raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "model instance disabled")
        model_code = instance.code
        context_window = instance.max_tokens
        provider = instance.provider
        if provider is not None:
            base_url = provider.base_url
            api_key = provider.api_key

    if not model_code:
        raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "default model is empty")

    policy = resolve_context_policy(
        config=None,
        model_context_window=context_window,
        raw_max_output_tokens=None,
        tools_enabled=False,
        settings=settings,
        agent_id=agent.id,
        model_code=model_code,
    )
    default_headers = None
    if base_url and "opencode" in base_url:
        default_headers = {"x-opencode-session": conv_id.hex[:8]}
    return _ModelSpec(
        code=model_code,
        context_window=policy.context_window,
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers,
        user_id=conversation.user_id,
        agent_id=agent.id,
        agent_name=agent.name,
        organization_id=agent.organization_id,
        model_instance_id=instance.id if instance is not None else None,
        provider_id=provider.id if provider is not None else None,
        provider_code=provider.code if provider is not None else None,
        input_price=instance.input_price if instance is not None else None,
        output_price=instance.output_price if instance is not None else None,
    )


def _source_label(source: object) -> str | None:
    if not isinstance(source, dict):
        return None
    document = source.get("document_name") or source.get("knowledge_base_name") or "来源"
    index = source.get("index")
    if index is None:
        return str(document)
    return f"[{index}] {document}"


def _to_step(raw: object) -> SummaryStep | None:
    if not isinstance(raw, dict):
        return None
    step_kind = raw.get("kind")
    if step_kind not in ("retrieval", "tool"):
        return None
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        name = str(step_kind)
    status = raw.get("status")
    if not isinstance(status, str) or not status:
        status = "done"
    output = raw.get("output")
    if not isinstance(output, str) or not output:
        output = None
    sources_raw = raw.get("sources")
    sources: tuple[str, ...] = ()
    if isinstance(sources_raw, list):
        sources = tuple(label for label in (_source_label(item) for item in sources_raw) if label)
    result = raw.get("result")
    return SummaryStep(
        kind=str(step_kind),
        name=name,
        status=status,
        output=output,
        sources=sources,
        result=result if isinstance(result, dict) else None,
    )


def _to_message(message: AiMessage, *, assistant: bool) -> SummaryMessage:
    if not assistant:
        return SummaryMessage(role="user", content=message.content)
    raw_steps = message.steps if isinstance(message.steps, list) else []
    steps = tuple(step for step in (_to_step(raw) for raw in raw_steps) if step is not None)
    return SummaryMessage(role="assistant", content=message.content, steps=steps)


def _to_turn(pair: tuple[AiMessage, AiMessage]) -> Turn:
    user, assistant = pair
    return (
        _to_message(user, assistant=False),
        _to_message(assistant, assistant=True),
    )


def _pending_users(messages: Sequence[AiMessage]) -> tuple[SummaryMessage, ...]:
    return tuple(SummaryMessage(role="user", content=message.content) for message in messages)


def _select_prefix(messages: Sequence[AiMessage], target_id: UUID, *, window_full: bool) -> list[AiMessage] | None:
    """按 target 截取可处理前缀；目标不在窗口且窗口已满时返回整个窗口。"""
    target_index = next(
        (index for index, message in enumerate(messages) if message.id == target_id),
        None,
    )
    if target_index is not None:
        return list(messages[: target_index + 1])
    if window_full:
        return list(messages)
    return None


async def _mark_failed_safely(
    conv_id: UUID,
    *,
    owner: str,
    expected_version: int,
    exc: Exception,
) -> None:
    """失败落库：新短事务 + 取消屏蔽；返回 False 时只记日志，绝不覆盖。"""
    error = _safe_error_text(exc)
    ok = False
    try:
        with CancelScope(shield=True):
            async with AsyncSessionLocal() as db:
                ok = await ConversationSummaryRepository(db).mark_failed(
                    conv_id,
                    owner=owner,
                    expected_version=expected_version,
                    error=error,
                    now=utcnow(),
                )
                if ok:
                    await db.commit()
                else:
                    await db.rollback()
    except Exception:  # noqa: BLE001 - 失败落库本身失败只记日志
        logger.bind(event="ai_summary.mark_failed.failed", conversation_id=conv_id).exception(
            "摘要失败状态落库失败 conversation={}", conv_id
        )
        return
    if not ok:
        logger.bind(
            event="ai_summary.mark_failed_rejected",
            conversation_id=conv_id,
            expected_version=expected_version,
        ).warning("摘要失败状态被拒绝写入（租约/版本已变）")


async def _mark_failed_if_possible(
    conv_id: UUID,
    *,
    owner: str,
    state: _RunState,
    exc: Exception,
) -> None:
    if state.version is None:
        return
    await _mark_failed_safely(conv_id, owner=owner, expected_version=state.version, exc=exc)


async def _run(
    ctx: dict,
    conv_id: UUID,
    *,
    owner: str,
    settings: Settings,
    state: _RunState,
) -> dict:
    # ---- 取租约：只读判定与加锁分属两个 Session ----
    async with AsyncSessionLocal() as db:
        record = await ConversationSummaryRepository(db).get_by_conversation(conv_id)
        if record is None:
            return {"ok": True, "skipped": "summary_missing"}
        status = record.status
        target_id = record.requested_through_message_id
        expected_version = record.summary_version

    if status not in (
        SummaryStatus.PENDING.value,
        SummaryStatus.RUNNING.value,
        SummaryStatus.FAILED.value,
    ):
        return {"ok": True, "skipped": "not_pending"}
    if target_id is None:
        return {"ok": True, "skipped": "target_missing"}

    async with AsyncSessionLocal() as db:
        acquired = await ConversationSummaryRepository(db).acquire_lease(
            conv_id,
            owner=owner,
            expected_version=expected_version,
            now=utcnow(),
            lease_seconds=settings.ai_summary_lease_seconds,
        )
        if acquired:
            await db.commit()
        else:
            await db.rollback()
    if not acquired:
        return {"ok": True, "skipped": "lease_not_acquired"}

    # ---- 加载数据 + 解析模型（短事务，随后关闭）----
    async with AsyncSessionLocal() as db:
        record = await ConversationSummaryRepository(db).get_by_conversation(conv_id)
        if record is None or record.requested_through_message_id is None:
            return {"ok": True, "skipped": "target_missing"}

        target_id = record.requested_through_message_id
        covered_id = record.covered_through_message_id
        existing_summary = record.summary_content
        previous_count = record.covered_message_count
        version = record.summary_version
        state.version = version

        load_limit = (
            settings.ai_summary_max_batches_per_run * settings.ai_summary_batch_max_turns * _LOAD_MESSAGES_PER_TURN
        )
        messages = await MessageRepository(db).list_after(conv_id, covered_id, limit=load_limit)
        if messages is None:
            raise SummaryInputError("cursor_not_found")

        prefix = _select_prefix(messages, target_id, window_full=len(messages) >= load_limit)
        if prefix is None:
            raise SummaryInputError("target_not_found")
        selection = pair_complete_turns(prefix)
        if not selection.pairs:
            logger.bind(
                event="ai_summary.no_complete_turns",
                conversation_id=conv_id,
                loaded_messages=len(prefix),
                pending_user_count=len(selection.pending_users),
                orphan_assistant_count=len(selection.orphan_assistants),
                load_limit=load_limit,
            ).warning("摘要窗口内没有完整 Turn，放弃本次处理（不做无界加载）")
            raise SummaryInputError("no_complete_turns")

        accounted = 2 * len(selection.pairs) + len(selection.pending_users) + len(selection.orphan_assistants)
        if accounted != len(prefix):
            raise SummaryInputError("coverage_mismatch")

        turns = [_to_turn(pair) for pair in selection.pairs]
        positions = {message.id: index for index, message in enumerate(prefix)}
        model_spec = await _resolve_model(db, conv_id, settings)
        state.model_spec = model_spec

    # ---- 生成：不持有数据库事务；单次最多处理 max_batches 批 ----
    budget = resolve_summary_budget(model_spec.context_window, settings)
    max_batches = settings.ai_summary_max_batches_per_run
    llm = build_summary_llm(
        model_spec.code,
        api_key=model_spec.api_key,
        base_url=model_spec.base_url,
        default_headers=model_spec.default_headers,
        max_output_tokens=budget.max_output_tokens,
    )
    # 先规划再切片；生成器对 turns[:processed] 重新规划的批次与这里一致（贪心前缀）
    candidate = turns[: max_batches * budget.max_turns]
    batches = plan_summary_batches(candidate, budget)[:max_batches]
    processed = sum(len(batch.turns) for batch in batches)
    state.planned_batch_count = len(batches)

    # 提交边界：最后一个已处理 Turn 的 assistant；boundary 之后的消息留待下次
    boundary = selection.pairs[processed - 1][1]
    boundary_index = positions[boundary.id]
    partial_count = boundary_index + 1
    pending_before = tuple(message for message in selection.pending_users if positions[message.id] < boundary_index)
    orphan_before = tuple(message for message in selection.orphan_assistants if positions[message.id] < boundary_index)
    if 2 * processed + len(pending_before) + len(orphan_before) != partial_count:
        raise SummaryInputError("coverage_mismatch")

    async def _renew_lease(_index: int) -> None:
        """每批 LLM 调用前续租；失败立即中止（不提交、不重试）。"""
        async with AsyncSessionLocal() as renew_db:
            renewed = await ConversationSummaryRepository(renew_db).renew_lease(
                conv_id,
                owner=owner,
                now=utcnow(),
                lease_seconds=settings.ai_summary_lease_seconds,
            )
            if renewed:
                await renew_db.commit()
            else:
                await renew_db.rollback()
        if not renewed:
            raise SummaryLeaseLostError(conv_id)

    meter = SummaryUsageMeter()
    generation_started = time.perf_counter()
    try:
        result = await generate_summary(
            llm,
            existing_summary or None,
            turns[:processed],
            budget,
            pending_users=_pending_users(pending_before),
            before_batch=_renew_lease,
            meter=meter,
        )
    except get_cancelled_exc_class():
        # 协作式取消：尽力写入已累计 Usage；取消异常原样抛出
        state.generation_latency_ms = round((time.perf_counter() - generation_started) * 1000)
        state.usage = meter.usage
        state.completed_batch_count = meter.completed_batches
        await _persist_partial_usage_safely(conv_id, state)
        raise
    except Exception:
        # 普通业务异常：写部分 Usage 后原样抛出，不覆盖原始异常
        state.generation_latency_ms = round((time.perf_counter() - generation_started) * 1000)
        state.usage = meter.usage
        state.completed_batch_count = meter.completed_batches
        await _persist_partial_usage_safely(conv_id, state)
        raise
    else:
        state.generation_latency_ms = round((time.perf_counter() - generation_started) * 1000)
        state.usage = result.usage
        state.completed_batch_count = meter.completed_batches
        state.summary_token_count = result.summary_token_count
        # token 在生成返回时已实际消耗：先写用量，再提交摘要
        state.usage_record_id = await record_summary_usage(**_usage_kwargs(conv_id, state, status=1))

    # ---- 原子提交摘要 + 游标（新短事务）----
    committed = False
    pending_target: UUID | None = None
    async with AsyncSessionLocal() as db:
        repo = ConversationSummaryRepository(db)
        committed = await repo.commit_summary(
            conv_id,
            owner=owner,
            expected_version=version,
            summary_content=result.summary,
            covered_through_message_id=boundary.id,
            covered_message_count=previous_count + partial_count,
            summary_token_count=result.summary_token_count,
            now=utcnow(),
        )
        if committed:
            await db.commit()
            record = await repo.get_by_conversation(conv_id)
            if (
                record is not None
                and record.status == SummaryStatus.PENDING.value
                and record.requested_through_message_id is not None
            ):
                pending_target = record.requested_through_message_id
        else:
            await db.rollback()

    if not committed:
        await _write_audit(
            conv_id,
            state,
            status=SummaryAuditStatus.FAILED,
            will_retry=False,
            error_code=SummaryAuditErrorCode.COMMIT_REJECTED,
            error_msg="commit_summary rejected (lease/version changed)",
        )
        logger.bind(
            event="ai_summary.commit_rejected",
            conversation_id=conv_id,
            run_id=state.run_id,
            version=version,
        ).warning("摘要提交被拒绝（租约/版本已变），丢弃本次结果")
        return {"ok": False, "skipped": "lease_lost"}

    state.version_after = version + 1
    state.cursor = boundary.id
    state.covered_delta = partial_count
    state.covered_total = previous_count + partial_count
    await _write_audit(
        conv_id,
        state,
        status=SummaryAuditStatus.SUCCESS,
        will_retry=False,
    )

    if pending_target is not None:
        try:
            from app.tasks.worker import enqueue_job

            await enqueue_job("summarize_conversation", conv_id.hex)
        except Exception:  # noqa: BLE001 - 入队失败留待下一次触发补入队
            logger.bind(
                event="ai_summary.followup_enqueue_failed",
                conversation_id=conv_id,
            ).exception("摘要续跑入队失败 conversation={}", conv_id)

    if orphan_before:
        logger.bind(
            event="ai_summary.orphan_assistants_skipped",
            conversation_id=conv_id,
            skipped_orphan_assistant_count=len(orphan_before),
        ).warning("孤立 assistant 无配对 user，不进入摘要，仅计入覆盖")

    logger.bind(
        event="ai_summary.committed",
        conversation_id=conv_id,
        run_id=state.run_id,
        batch_count=result.batch_count,
        max_batches_per_run=max_batches,
        total_tokens=result.usage.total_tokens,
        estimated=result.usage.estimated,
        covered_message_count=previous_count + partial_count,
        processed_pair_count=processed,
        pending_user_count=len(pending_before),
        skipped_orphan_assistant_count=len(orphan_before),
        unprocessed_message_count=len(prefix) - partial_count,
    ).info(
        "摘要提交成功 conversation={} batches={} pairs={} pending={} orphan={} unprocessed={}",
        conv_id,
        result.batch_count,
        processed,
        len(pending_before),
        len(orphan_before),
        len(prefix) - partial_count,
    )
    return {
        "ok": True,
        "batch_count": result.batch_count,
        "total_tokens": result.usage.total_tokens,
        "estimated": result.usage.estimated,
        "covered_message_count": previous_count + partial_count,
        "processed_pair_count": processed,
        "pending_user_count": len(pending_before),
        "skipped_orphan_assistant_count": len(orphan_before),
        "unprocessed_message_count": len(prefix) - partial_count,
    }


async def run_summary_task(ctx: dict, conversation_id: str) -> dict:
    """ARQ 任务入口：分类失败、决定重试或落库。"""
    settings = get_settings()
    if not settings.ai_summary_enabled:
        return {"ok": True, "skipped": "disabled"}
    try:
        conv_id = UUID(conversation_id)
    except (ValueError, TypeError, AttributeError):
        logger.bind(
            event="ai_summary.invalid_conversation_id",
            conversation_id=conversation_id,
        ).warning("摘要任务收到非法 conversation_id={}", conversation_id)
        return {"ok": False, "reason": "invalid_conversation_id"}

    owner = f"summary:{ctx.get('job_id') or conv_id.hex}"
    attempt, _ = _retry_plan(ctx, settings.ai_summary_max_tries, retryable=False)
    state = _RunState(
        run_id=uuid4(),
        request_id=str(ctx["job_id"]) if ctx.get("job_id") else None,
        attempt=attempt,
    )
    try:
        return await _run(ctx, conv_id, owner=owner, settings=settings, state=state)
    except Retry:
        raise
    except SummaryLeaseLostError as exc:
        await _write_audit(
            conv_id,
            state,
            status=SummaryAuditStatus.LEASE_LOST,
            will_retry=False,
            error_code=SummaryAuditErrorCode.LEASE_LOST,
            error_msg=_safe_error_text(exc),
        )
        logger.bind(
            event="ai_summary.lease_lost",
            conversation_id=conv_id,
            run_id=state.run_id,
        ).warning("摘要续租失败，已中止且不提交 conversation={}", conv_id)
        return {"ok": False, "skipped": "lease_lost"}
    except (SummaryBudgetError, SummaryInputError, SummaryOutputInvalidError) as exc:
        attempt, will_retry = _retry_plan(ctx, settings.ai_summary_max_tries, retryable=False)
        state.attempt = attempt
        await _mark_failed_if_possible(conv_id, owner=owner, state=state, exc=exc)
        await _write_audit(
            conv_id,
            state,
            status=SummaryAuditStatus.FAILED,
            will_retry=will_retry,
            error_code=_audit_error_code(exc),
            error_msg=_safe_error_text(exc),
        )
        return {"ok": False, "reason": _reason_of(exc)}
    except SummaryLlmError as exc:
        attempt, will_retry = _retry_plan(ctx, settings.ai_summary_max_tries, retryable=True)
        state.attempt = attempt
        if not will_retry:
            await _mark_failed_if_possible(conv_id, owner=owner, state=state, exc=exc)
        await _write_audit(
            conv_id,
            state,
            status=SummaryAuditStatus.FAILED,
            will_retry=will_retry,
            error_code=SummaryAuditErrorCode.LLM_ERROR,
            error_msg=_safe_error_text(exc),
        )
        if will_retry:
            raise Retry(defer=1) from exc
        return {"ok": False, "reason": "llm_error"}
    except Exception as exc:  # noqa: BLE001 - 未预期异常最多重试到上限
        attempt, will_retry = _retry_plan(ctx, settings.ai_summary_max_tries, retryable=True)
        state.attempt = attempt
        if not will_retry:
            await _mark_failed_if_possible(conv_id, owner=owner, state=state, exc=exc)
        await _write_audit(
            conv_id,
            state,
            status=SummaryAuditStatus.FAILED,
            will_retry=will_retry,
            error_code=SummaryAuditErrorCode.INTERNAL_ERROR,
            error_msg=_safe_error_text(exc),
        )
        if will_retry:
            raise Retry(defer=1) from exc
        return {"ok": False, "reason": type(exc).__name__}


async def recover_stale_summaries() -> int:
    """巡检遗留 RUNNING 与丢失入队的 PENDING，并补入队；返回入队数。"""
    settings = get_settings()
    if not settings.ai_summary_enabled:
        return 0

    now = utcnow()
    async with AsyncSessionLocal() as db:
        conv_ids = await ConversationSummaryRepository(db).recover_stale(
            now=now,
            pending_before=now - timedelta(seconds=settings.ai_summary_lease_seconds),
            limit=_RECOVER_BATCH,
        )
        await db.commit()

    enqueued = 0
    if conv_ids:
        from app.tasks.worker import enqueue_job

        for conv_id in conv_ids:
            try:
                await enqueue_job("summarize_conversation", conv_id.hex)
            except Exception:  # noqa: BLE001 - Redis 不可用时留待下一轮巡检
                logger.bind(
                    event="ai_summary.recover_enqueue_failed",
                    conversation_id=conv_id,
                    candidates=len(conv_ids),
                ).exception("摘要巡检补入队失败，中止本轮 conversation={}", conv_id)
                break
            enqueued += 1

    logger.bind(
        event="ai_summary.recovered",
        candidates=len(conv_ids),
        enqueued=enqueued,
    ).info("摘要巡检完成 candidates={} enqueued={}", len(conv_ids), enqueued)
    return enqueued
