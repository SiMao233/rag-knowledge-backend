"""Conversation Summary Worker：取租约、加载增量消息、解析模型、生成并原子提交。

5.3 只做基础版本：一次处理全部待摘要批次，不实现批次上限、批次间续租、
遗留 RUNNING 巡检（5.4）。大 backlog 不保证在 job_timeout 内完成。
"""

from dataclasses import dataclass
from uuid import UUID

from anyio import CancelScope
from arq import Retry
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.database import AsyncSessionLocal
from app.modules.agent.management.repository import AgentRepository
from app.modules.agent.model.repository import ModelInstanceRepository
from app.modules.ai.chat.context.policy import resolve_context_policy
from app.modules.ai.model import AiMessage
from app.modules.ai.repository import ConversationRepository, MessageRepository
from app.modules.ai.summarization.generator import (
    SummaryBudgetError,
    SummaryConfigError,
    SummaryConfigReason,
    SummaryInputError,
    SummaryLlmError,
    SummaryOutputInvalidError,
    build_summary_llm,
    generate_summary,
    resolve_summary_budget,
)
from app.modules.ai.summarization.model import SummaryStatus
from app.modules.ai.summarization.prompts import SummaryMessage, SummaryStep, Turn
from app.modules.ai.summarization.repository import (
    ConversationSummaryRepository,
    utcnow,
)
from app.modules.ai.summarization.trigger import (
    TurnSelection,
    pair_complete_turns,
)


@dataclass(frozen=True, slots=True)
class _ModelSpec:
    code: str
    context_window: int
    api_key: str | None
    base_url: str | None
    default_headers: dict[str, str] | None


@dataclass(slots=True)
class _RunState:
    version: int | None = None


def _job_try(ctx: dict) -> int:
    try:
        return int(ctx.get("job_try", 1))
    except (TypeError, ValueError):
        return 1


def _reason_of(exc: Exception) -> str:
    if isinstance(exc, SummaryConfigError):
        return exc.reason.value
    if isinstance(exc, (SummaryInputError, SummaryOutputInvalidError)):
        return exc.reason
    return type(exc).__name__


async def _resolve_model(
    db: AsyncSession, conv_id: UUID, settings: Settings
) -> _ModelSpec:
    """按会话重新解析模型；窗口复用 Chat 的 resolve_context_policy。"""
    conversation = await ConversationRepository(db).get_by_id(conv_id)
    if conversation is None:
        raise SummaryConfigError(
            SummaryConfigReason.LLM_NOT_CONFIGURED, "conversation not found"
        )
    agent = await AgentRepository(db).get_by_id(conversation.agent_id)
    if agent is None:
        raise SummaryConfigError(
            SummaryConfigReason.LLM_NOT_CONFIGURED, "agent not found"
        )

    model_code = settings.ai_default_model
    context_window: int | None = None
    api_key: str | None = None
    base_url: str | None = None

    if agent.model_id is not None:
        instance = await ModelInstanceRepository(db).get_by_id(agent.model_id)
        if instance is None:
            raise SummaryConfigError(
                SummaryConfigReason.LLM_NOT_CONFIGURED, "model instance not found"
            )
        if instance.status != 1:
            raise SummaryConfigError(
                SummaryConfigReason.LLM_NOT_CONFIGURED, "model instance disabled"
            )
        model_code = instance.code
        context_window = instance.max_tokens
        provider = instance.provider
        if provider is not None:
            base_url = provider.base_url
            api_key = provider.api_key

    if not model_code:
        raise SummaryConfigError(
            SummaryConfigReason.LLM_NOT_CONFIGURED, "default model is empty"
        )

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
    )


def _source_label(source: object) -> str | None:
    if not isinstance(source, dict):
        return None
    document = (
        source.get("document_name")
        or source.get("knowledge_base_name")
        or "来源"
    )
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
        sources = tuple(
            label for label in (_source_label(item) for item in sources_raw) if label
        )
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
    steps = tuple(
        step for step in (_to_step(raw) for raw in raw_steps) if step is not None
    )
    return SummaryMessage(role="assistant", content=message.content, steps=steps)


def _to_turn(pair: tuple[AiMessage, AiMessage]) -> Turn:
    user, assistant = pair
    return (
        _to_message(user, assistant=False),
        _to_message(assistant, assistant=True),
    )


def _pending_users(selection: TurnSelection) -> tuple[SummaryMessage, ...]:
    return tuple(
        SummaryMessage(role="user", content=message.content)
        for message in selection.pending_users
    )


async def _mark_failed_safely(
    conv_id: UUID,
    *,
    owner: str,
    expected_version: int,
    exc: Exception,
) -> None:
    """失败落库：新短事务 + 取消屏蔽；返回 False 时只记日志，绝不覆盖。"""
    error = f"{type(exc).__name__}: {exc}"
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
        logger.bind(
            event="ai_summary.mark_failed.failed", conversation_id=conv_id
        ).exception("摘要失败状态落库失败 conversation={}", conv_id)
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
    await _mark_failed_safely(
        conv_id, owner=owner, expected_version=state.version, exc=exc
    )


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

        messages = await MessageRepository(db).list_after(conv_id, covered_id)
        if messages is None:
            raise SummaryInputError("cursor_not_found")
        target_index = next(
            (index for index, message in enumerate(messages) if message.id == target_id),
            None,
        )
        if target_index is None:
            raise SummaryInputError("target_not_found")
        prefix = messages[: target_index + 1]
        selection = pair_complete_turns(prefix)
        if not selection.pairs:
            raise SummaryInputError("no_complete_turns")

        accounted = (
            2 * len(selection.pairs)
            + len(selection.pending_users)
            + len(selection.orphan_assistants)
        )
        if accounted != len(prefix):
            raise SummaryInputError("coverage_mismatch")

        turns = [_to_turn(pair) for pair in selection.pairs]
        pending_users = _pending_users(selection)
        prefix_count = len(prefix)
        model_spec = await _resolve_model(db, conv_id, settings)

    # ---- 生成：不持有数据库事务 ----
    # shortcut: 一次处理全部批次，不限批、不续租；大 backlog 由 5.4 处理。
    budget = resolve_summary_budget(model_spec.context_window, settings)
    llm = build_summary_llm(
        model_spec.code,
        api_key=model_spec.api_key,
        base_url=model_spec.base_url,
        default_headers=model_spec.default_headers,
        max_output_tokens=budget.max_output_tokens,
    )
    result = await generate_summary(
        llm,
        existing_summary or None,
        turns,
        budget,
        pending_users=pending_users,
    )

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
            covered_through_message_id=target_id,
            covered_message_count=previous_count + prefix_count,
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
        logger.bind(
            event="ai_summary.commit_rejected",
            conversation_id=conv_id,
            version=version,
        ).warning("摘要提交被拒绝（租约/版本已变），丢弃本次结果")
        return {"ok": False, "skipped": "lease_lost"}

    if pending_target is not None:
        try:
            from app.tasks.worker import enqueue_job

            await enqueue_job("summarize_conversation", conv_id.hex)
        except Exception:  # noqa: BLE001 - 入队失败留待下一次触发补入队
            logger.bind(
                event="ai_summary.followup_enqueue_failed",
                conversation_id=conv_id,
            ).exception("摘要续跑入队失败 conversation={}", conv_id)

    logger.bind(
        event="ai_summary.committed",
        conversation_id=conv_id,
        batch_count=result.batch_count,
        total_tokens=result.usage.total_tokens,
        estimated=result.usage.estimated,
        covered_message_count=previous_count + prefix_count,
        pair_count=len(selection.pairs),
        pending_user_count=len(selection.pending_users),
        orphan_assistant_count=len(selection.orphan_assistants),
    ).info(
        "摘要提交成功 conversation={} batches={} pairs={} pending={} orphan={}",
        conv_id,
        result.batch_count,
        len(selection.pairs),
        len(selection.pending_users),
        len(selection.orphan_assistants),
    )
    return {
        "ok": True,
        "batch_count": result.batch_count,
        "total_tokens": result.usage.total_tokens,
        "estimated": result.usage.estimated,
        "covered_message_count": previous_count + prefix_count,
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
    state = _RunState()
    try:
        return await _run(
            ctx, conv_id, owner=owner, settings=settings, state=state
        )
    except Retry:
        raise
    except (SummaryBudgetError, SummaryInputError, SummaryOutputInvalidError) as exc:
        await _mark_failed_if_possible(
            conv_id, owner=owner, state=state, exc=exc
        )
        return {"ok": False, "reason": _reason_of(exc)}
    except SummaryLlmError as exc:
        if _job_try(ctx) < settings.ai_summary_max_tries:
            raise Retry(defer=1) from exc
        await _mark_failed_if_possible(
            conv_id, owner=owner, state=state, exc=exc
        )
        return {"ok": False, "reason": "llm_error"}
    except Exception as exc:  # noqa: BLE001 - 未预期异常最多重试到上限
        if _job_try(ctx) < settings.ai_summary_max_tries:
            raise Retry(defer=1) from exc
        await _mark_failed_if_possible(
            conv_id, owner=owner, state=state, exc=exc
        )
        return {"ok": False, "reason": type(exc).__name__}
