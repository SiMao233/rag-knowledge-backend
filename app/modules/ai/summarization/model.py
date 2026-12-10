"""会话摘要数据模型（ai_conversation_summary）。

每个 Conversation 一条当前摘要；原始消息永不因摘要而删除。
摘要正文与覆盖游标是派生数据：任务失败时保留上一版本，不因失败清空。
"""

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.common.enums import BaseEnum
from app.core.database import Base, TimestampMixin

_LONG_TEXT = Text().with_variant(MEDIUMTEXT(), "mysql")


class SummaryStatus(BaseEnum):
    """摘要任务状态；FAILED 只表示最近一次失败，旧摘要仍然有效。"""

    IDLE = "IDLE"
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    FAILED = "FAILED"


class SummaryRequestOutcome(BaseEnum):
    """`request()` 的结果；只有 REQUESTED 发生了写库。"""

    REQUESTED = "requested"
    ALREADY_COVERED = "already_covered"
    STALE_TARGET = "stale_target"
    TARGET_NOT_FOUND = "target_not_found"
    TARGET_CONVERSATION_MISMATCH = "target_conversation_mismatch"
    SUMMARY_NOT_FOUND = "summary_not_found"


class AiConversationSummary(TimestampMixin, Base):
    """Conversation 级当前摘要。"""

    __tablename__ = "ai_conversation_summary"
    __table_args__ = (
        UniqueConstraint(
            "conversation_id", name="uq_ai_conversation_summary_conversation"
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)

    # 所属会话（删除会话级联删除摘要）
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("ai_conversation.id", ondelete="CASCADE"),
        nullable=False,
    )

    # 当前摘要正文
    summary_content: Mapped[str] = mapped_column(
        _LONG_TEXT, nullable=False, default=""
    )
    # 每次成功提交 +1；乐观并发校验依据
    summary_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # 摘要已覆盖到的最后一条消息（位置由 (create_time, id) 排序确定）
    covered_through_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    covered_message_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    summary_token_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )

    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=SummaryStatus.IDLE.value
    )

    # 当前待处理目标；只允许单调前进
    requested_through_message_id: Mapped[UUID | None] = mapped_column(
        Uuid, nullable=True
    )

    # 任务租约（naive UTC）；过期后旧 Worker 失去写权限
    lease_owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    last_summarized_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
