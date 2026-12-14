"""Conversation Summary 触发：配对未摘要消息、选择目标、写入 PENDING 并入队。

本模块只负责「什么时候摘要、摘要到哪里」，不生成摘要正文。
孤立 user（失败/取消轮次、被后续 user 覆盖）作为未完成请求保留给 Worker，
不再静默丢弃；孤立 assistant 明确跳过并计数，游标仍可安全前进。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import anyio
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.database import AsyncSessionLocal
from app.modules.ai.chat.context.estimator import TokenCounter, default_token_counter
from app.modules.ai.model import AiMessage
from app.modules.ai.repository import MessageRepository
from app.modules.ai.summarization.model import (
    SummaryRequestOutcome,
    SummaryStatus,
)
from app.modules.ai.summarization.repository import ConversationSummaryRepository

# 每条消息最多占 2 条；4 倍余量容忍 pending user / 孤立 assistant。
_SUMMARY_MESSAGES_PER_TURN = 4


def summary_load_limit(settings: Settings) -> int:
    """Worker 单次加载上限；触发读取与 Worker 共用同一口径。"""
    return (
        settings.ai_summary_max_batches_per_run
        * settings.ai_summary_batch_max_turns
        * _SUMMARY_MESSAGES_PER_TURN
    )


def summary_trigger_load_limit(settings: Settings) -> int:
    """触发读取窗口：不小于 Worker 窗口，并覆盖触发阈值所需轮数。

    窗口满说明后面还有积压，触发直接按窗口选取目标，不再扫描全部未摘要
    历史；否则长会话或摘要故障时，聊天响应会为了 Token 估算拖到超时。
    """
    threshold_turns = (
        settings.ai_summary_trigger_turns
        + settings.ai_summary_keep_recent_turns
        + 1
    )
    return max(
        summary_load_limit(settings),
        threshold_turns * _SUMMARY_MESSAGES_PER_TURN,
    )


@dataclass(frozen=True, slots=True)
class TurnSelection:
    """未摘要消息的分类结果；覆盖等式恒成立。"""

    pairs: tuple[tuple[AiMessage, AiMessage], ...]
    pending_users: tuple[AiMessage, ...]
    orphan_assistants: tuple[AiMessage, ...]


def pair_complete_turns(messages: Sequence[AiMessage]) -> TurnSelection:
    """容忍失败轮次的配对：旧 user 与末尾 user 进入 pending_users。"""
    pairs: list[tuple[AiMessage, AiMessage]] = []
    pending_users: list[AiMessage] = []
    orphan_assistants: list[AiMessage] = []
    pending_user: AiMessage | None = None

    for message in messages:
        if message.role == "user":
            if pending_user is not None:
                pending_users.append(pending_user)
            pending_user = message
        elif message.role == "assistant":
            if pending_user is not None:
                pairs.append((pending_user, message))
                pending_user = None
            else:
                orphan_assistants.append(message)
        else:
            # schema 只写 user/assistant；未知 role 视为数据异常并明确跳过
            logger.bind(
                event="ai_summary.unknown_role",
                message_id=message.id,
                role=message.role,
            ).warning("忽略未知消息 role={}", message.role)
            orphan_assistants.append(message)

    if pending_user is not None:
        pending_users.append(pending_user)
    return TurnSelection(
        pairs=tuple(pairs),
        pending_users=tuple(pending_users),
        orphan_assistants=tuple(orphan_assistants),
    )


def should_trigger(
    selection: TurnSelection,
    settings: Settings,
    counter: TokenCounter | None = None,
) -> bool:
    """未摘要完整 Turn 达到轮数或 Token 阈值（OR）时触发。"""
    keep_recent = settings.ai_summary_keep_recent_turns
    if len(selection.pairs) <= keep_recent:
        return False

    counter = counter or default_token_counter()
    history: list[tuple[str, str]] = []
    for user, assistant in selection.pairs:
        history.append((user.role, user.content))
        history.append((assistant.role, assistant.content))
    history.extend(("user", message.content) for message in selection.pending_users)

    tokens = counter.count_history(history)
    return (
        tokens >= settings.ai_summary_trigger_tokens
        or len(selection.pairs) >= settings.ai_summary_trigger_turns
    )


def select_target(
    selection: TurnSelection, keep_recent_turns: int
) -> UUID | None:
    """返回可摘要前缀最后一条 assistant 的消息 ID。"""
    cutoff = max(0, len(selection.pairs) - keep_recent_turns)
    eligible = selection.pairs[:cutoff]
    if not eligible:
        return None
    return eligible[-1][1].id


async def select_summary_target(
    db: AsyncSession,
    conversation_id: UUID,
    message_id: UUID,
    settings: Settings,
) -> UUID | None:
    """只读判断本次落库后是否应触发；不写库。

    读取有界：窗口满说明后面还有积压，按窗口选取可摘要前缀；只有积压
    全部装入窗口时才做完整的阈值判断。
    """
    if not settings.ai_summary_enabled:
        return None

    record = await ConversationSummaryRepository(db).get_by_conversation(
        conversation_id
    )
    cursor = record.covered_through_message_id if record is not None else None
    load_limit = summary_trigger_load_limit(settings)
    # 多读一条：只有真的还有后续，才算“窗口满”，避免恰好等于窗口时误判。
    messages = await MessageRepository(db).list_after(
        conversation_id, cursor, limit=load_limit + 1
    )
    if messages is None:
        logger.bind(
            event="ai_summary.trigger.cursor_not_found",
            conversation_id=conversation_id,
            cursor_message_id=cursor,
        ).warning("摘要游标消息不存在，跳过本次触发")
        return None

    window_full = len(messages) > load_limit
    if window_full:
        messages = messages[:load_limit]
    selection = pair_complete_turns(messages)
    if window_full:
        # 窗口已满：还有更多未摘要消息。窗口本身就是下一个处理单元，
        # 不再要求触发消息在窗口内，也不再估算整个积压的 Token。
        return select_target(selection, settings.ai_summary_keep_recent_turns)

    if message_id not in {message.id for message in messages}:
        return None
    if not should_trigger(selection, settings):
        return None
    return select_target(selection, settings.ai_summary_keep_recent_turns)


async def request_summary(
    conversation_id: UUID, target_message_id: UUID
) -> UUID | None:
    """写入 PENDING 并推进目标；返回需要入队的目标（None 表示不入队）。

    读判定 Session 与加锁 Session 必须分开：`expire_on_commit=False` 下，
    同一 Session 先读后锁会让 `SELECT ... FOR UPDATE` 返回 identity map 旧对象。
    """
    async with AsyncSessionLocal() as db:
        repo = ConversationSummaryRepository(db)
        record = await repo.get_by_conversation(conversation_id)
        if record is None:
            await repo.get_or_create(conversation_id)
        await db.commit()

    async with AsyncSessionLocal() as db:
        repo = ConversationSummaryRepository(db)
        outcome = await repo.request(
            conversation_id, target_message_id=target_message_id
        )
        record = await repo.get_by_conversation(conversation_id)
        status = record.status if record is not None else None
        requested = (
            record.requested_through_message_id if record is not None else None
        )
        await db.commit()

    if outcome == SummaryRequestOutcome.REQUESTED:
        return target_message_id
    if (
        outcome == SummaryRequestOutcome.STALE_TARGET
        and status == SummaryStatus.PENDING.value
        and requested is not None
    ):
        # PENDING 任务可能丢失：补一次入队，目标沿用已记录的最新值
        return requested
    return None


async def trigger_summary_after_turn(
    conversation_id: UUID, message_id: UUID
) -> None:
    """聊天落库后的触发入口；任何失败只告警，不影响聊天。"""
    try:
        settings = get_settings()
        async with AsyncSessionLocal() as db:
            target = await select_summary_target(
                db, conversation_id, message_id, settings
            )
        if target is None:
            return
        target_to_enqueue = await request_summary(conversation_id, target)
        if target_to_enqueue is None:
            return
        from app.tasks.worker import enqueue_job

        await enqueue_job("summarize_conversation", conversation_id.hex)
    except Exception:  # noqa: BLE001 - 触发是旁路能力
        logger.bind(
            event="ai_summary.trigger.failed",
            conversation_id=conversation_id,
        ).exception("AI 摘要触发失败 conversation={}", conversation_id)


async def trigger_summary_safely(
    conversation_id: UUID | None, message_id: UUID | None
) -> None:
    """带开关与超时的安全入口，供同步 / 流式 Chat 收尾调用。"""
    if conversation_id is None or message_id is None:
        return
    settings = get_settings()
    if not settings.ai_summary_enabled:
        return
    try:
        with anyio.fail_after(settings.ai_summary_trigger_timeout_ms / 1000):
            await trigger_summary_after_turn(conversation_id, message_id)
    except Exception:  # noqa: BLE001 - 超时/异常都不得影响聊天
        logger.bind(
            event="ai_summary.trigger.failed",
            conversation_id=conversation_id,
        ).exception("AI 摘要触发失败或超时 conversation={}", conversation_id)
