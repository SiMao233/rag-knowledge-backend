"""Conversation Summary 数据访问。

事务边界（重要）：
- 本 Repository 不创建、不关闭 Session，也不调用 ``commit()`` / ``rollback()``；
  调用方必须传入独立短生命周期 Session，并在方法返回后立即提交。
- 写方法使用 ``SELECT ... FOR UPDATE`` 短事务；LLM 调用期间不得持有事务。
- 唯一键冲突用 ``begin_nested()`` 保存点处理，不污染调用方外层事务。
"""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.repository import BaseRepository
from app.modules.ai.model import AiMessage
from app.modules.ai.summarization.model import (
    AiConversationSummary,
    SummaryRequestOutcome,
    SummaryStatus,
)

# 消息位置：(create_time, id)，与 list_by_conversation 的排序完全一致
MessagePosition = tuple[datetime, UUID]


def is_after(left: MessagePosition, right: MessagePosition) -> bool:
    """left 是否严格晚于 right（与 ORDER BY create_time, id 同序）。"""
    return left > right


def lease_active(expires_at: datetime | None, now: datetime) -> bool:
    """租约是否仍然有效；时间为 naive UTC。"""
    return expires_at is not None and expires_at > now


def can_acquire_lease(
    record: AiConversationSummary,
    *,
    owner: str,
    expected_version: int,
    now: datetime,
) -> bool:
    """竞争获取租约的纯判定。

    - 非 RUNNING：直接获取；
    - RUNNING + 有效租约：仅原 owner 可续期；
    - RUNNING + 过期/空租约：任何 worker（含原 owner）重新竞争。
    """
    if record.summary_version != expected_version:
        return False
    if record.status != SummaryStatus.RUNNING.value:
        return True
    if lease_active(record.lease_expires_at, now):
        return record.lease_owner == owner
    return True


def can_renew_lease(
    record: AiConversationSummary, *, owner: str, now: datetime
) -> bool:
    """续期只对仍然有效的租约开放；过期后必须重新竞争。"""
    return (
        record.status == SummaryStatus.RUNNING.value
        and record.lease_owner == owner
        and lease_active(record.lease_expires_at, now)
    )


def can_write(
    record: AiConversationSummary,
    *,
    owner: str,
    expected_version: int,
    now: datetime,
) -> bool:
    """提交摘要 / 标记失败的前提：当前有效租约 + 版本未变。"""
    return (
        record.status == SummaryStatus.RUNNING.value
        and record.lease_owner == owner
        and record.summary_version == expected_version
        and lease_active(record.lease_expires_at, now)
    )


def utcnow() -> datetime:
    """数据库 DATETIME 是 naive UTC，统一口径避免 aware/naive 比较报错。"""
    return datetime.now(UTC).replace(tzinfo=None)


class ConversationSummaryRepository(BaseRepository):
    """Conversation Summary 数据访问。"""

    def __init__(self, db: AsyncSession) -> None:
        super().__init__(db, AiConversationSummary)

    async def get_by_conversation(
        self, conversation_id: UUID
    ) -> AiConversationSummary | None:
        stmt = select(AiConversationSummary).where(
            AiConversationSummary.conversation_id == conversation_id
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_or_create(self, conversation_id: UUID) -> AiConversationSummary:
        """查询或创建摘要记录；并发首次创建由唯一约束兜底。"""
        record = await self.get_by_conversation(conversation_id)
        if record is not None:
            return record

        record = AiConversationSummary(conversation_id=conversation_id)
        try:
            # 保存点只回滚本次 INSERT，不污染调用方外层事务
            async with self.db.begin_nested():
                self.db.add(record)
                await self.db.flush()
        except IntegrityError:
            if record in self.db:
                self.db.expunge(record)
            # 锁定读才能看到并发事务刚提交的行（REPEATABLE READ 下普通查询可能看不到）
            existing = await self._lock_summary(conversation_id)
            if existing is None:
                raise
            return existing
        return record

    async def request(
        self, conversation_id: UUID, *, target_message_id: UUID
    ) -> SummaryRequestOutcome:
        """推进待处理目标；只有 REQUESTED 会写库。"""
        record = await self._lock_summary(conversation_id)
        if record is None:
            return SummaryRequestOutcome.SUMMARY_NOT_FOUND

        target = await self._message_position(target_message_id)
        if target is None:
            return SummaryRequestOutcome.TARGET_NOT_FOUND
        target_time, target_id, target_conversation = target
        if target_conversation != conversation_id:
            return SummaryRequestOutcome.TARGET_CONVERSATION_MISMATCH

        target_pos: MessagePosition = (target_time, target_id)
        covered_pos = await self._position_of(record.covered_through_message_id)
        if covered_pos is not None and not is_after(target_pos, covered_pos):
            return SummaryRequestOutcome.ALREADY_COVERED

        requested_pos = await self._position_of(record.requested_through_message_id)
        if requested_pos is not None and not is_after(target_pos, requested_pos):
            return SummaryRequestOutcome.STALE_TARGET

        record.requested_through_message_id = target_id
        if record.status != SummaryStatus.RUNNING.value:
            record.status = SummaryStatus.PENDING.value
        await self.db.flush()
        return SummaryRequestOutcome.REQUESTED

    async def acquire_lease(
        self,
        conversation_id: UUID,
        *,
        owner: str,
        expected_version: int,
        now: datetime,
        lease_seconds: int,
    ) -> bool:
        record = await self._lock_summary(conversation_id)
        if record is None:
            return False
        if not can_acquire_lease(
            record, owner=owner, expected_version=expected_version, now=now
        ):
            return False
        record.status = SummaryStatus.RUNNING.value
        record.lease_owner = owner
        record.lease_expires_at = now + timedelta(seconds=lease_seconds)
        record.last_error = None
        await self.db.flush()
        return True

    async def renew_lease(
        self,
        conversation_id: UUID,
        *,
        owner: str,
        now: datetime,
        lease_seconds: int,
    ) -> bool:
        """仅在租约仍有效时续期；过期后返回 False，需重新竞争。"""
        record = await self._lock_summary(conversation_id)
        if record is None or not can_renew_lease(record, owner=owner, now=now):
            return False
        record.lease_expires_at = now + timedelta(seconds=lease_seconds)
        await self.db.flush()
        return True

    async def commit_summary(
        self,
        conversation_id: UUID,
        *,
        owner: str,
        expected_version: int,
        summary_content: str,
        covered_through_message_id: UUID,
        covered_message_count: int,
        summary_token_count: int,
        now: datetime,
    ) -> bool:
        """校验租约与版本后写入摘要；有更新目标时保持 PENDING。"""
        record = await self._lock_summary(conversation_id)
        if record is None or not can_write(
            record, owner=owner, expected_version=expected_version, now=now
        ):
            return False

        cursor = await self._message_position(covered_through_message_id)
        if cursor is None or cursor[2] != conversation_id:
            return False
        cursor_pos: MessagePosition = (cursor[0], cursor[1])
        # 覆盖游标只允许前进，防止误传旧游标导致重复摘要
        covered_pos = await self._position_of(record.covered_through_message_id)
        if covered_pos is not None and not is_after(cursor_pos, covered_pos):
            return False

        requested_pos = await self._position_of(record.requested_through_message_id)
        record.summary_content = summary_content
        record.summary_version = record.summary_version + 1
        record.covered_through_message_id = covered_through_message_id
        record.covered_message_count = covered_message_count
        record.summary_token_count = summary_token_count
        record.last_summarized_at = now
        record.last_error = None
        record.lease_owner = None
        record.lease_expires_at = None

        # 任务运行期间可能有更新的目标：不能把仍有待处理目标的任务置为 IDLE
        if requested_pos is not None and is_after(requested_pos, cursor_pos):
            record.status = SummaryStatus.PENDING.value
        else:
            record.status = SummaryStatus.IDLE.value
            record.requested_through_message_id = None
        await self.db.flush()
        return True

    async def mark_failed(
        self,
        conversation_id: UUID,
        *,
        owner: str,
        expected_version: int,
        error: str,
        now: datetime,
    ) -> bool:
        """标记失败；保留旧摘要与旧游标，租约过期后旧 Worker 无权写入。"""
        record = await self._lock_summary(conversation_id)
        if record is None or not can_write(
            record, owner=owner, expected_version=expected_version, now=now
        ):
            return False
        record.status = SummaryStatus.FAILED.value
        record.last_error = error[:500]
        record.lease_owner = None
        record.lease_expires_at = None
        await self.db.flush()
        return True

    # ---- 内部：位置解析与行锁 ----

    async def _lock_summary(
        self, conversation_id: UUID
    ) -> AiConversationSummary | None:
        stmt = (
            select(AiConversationSummary)
            .where(AiConversationSummary.conversation_id == conversation_id)
            .with_for_update()
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def _message_position(
        self, message_id: UUID
    ) -> tuple[datetime, UUID, UUID] | None:
        """返回 (create_time, id, conversation_id)；不存在返回 None。"""
        stmt = select(
            AiMessage.create_time, AiMessage.id, AiMessage.conversation_id
        ).where(AiMessage.id == message_id)
        row = (await self.db.execute(stmt)).first()
        if row is None:
            return None
        return row.create_time, row.id, row.conversation_id

    async def _position_of(self, message_id: UUID | None) -> MessagePosition | None:
        if message_id is None:
            return None
        row = await self._message_position(message_id)
        return None if row is None else (row[0], row[1])
