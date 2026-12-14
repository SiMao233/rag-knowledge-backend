"""会话摘要数据模型（ai_conversation_summary / ai_summary_audit）。

每个 Conversation 一条当前摘要；原始消息永不因摘要而删除。
摘要正文与覆盖游标是派生数据：任务失败时保留上一版本，不因失败清空。

`ai_summary_audit` 是 Worker 每次实际执行的终态审计（无外键、best-effort 写入），
与摘要主表/租约机制解耦。
"""

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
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


class SummaryAuditStatus:
    """摘要审计的终态结果（纯字符串常量，风格对齐 ChatAuditStatus）。"""

    SUCCESS = "success"
    FAILED = "failed"
    LEASE_LOST = "lease_lost"


class SummaryAuditErrorCode:
    """摘要审计错误码；与 Worker 异常分类一一对应。"""

    COMMIT_REJECTED = "COMMIT_REJECTED"
    LEASE_LOST = "LEASE_LOST"
    CONFIG_ERROR = "CONFIG_ERROR"
    BUDGET_ERROR = "BUDGET_ERROR"
    INPUT_ERROR = "INPUT_ERROR"
    OUTPUT_INVALID = "OUTPUT_INVALID"
    LLM_ERROR = "LLM_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class AiConversationSummary(TimestampMixin, Base):
    """Conversation 级当前摘要。"""

    __tablename__ = "ai_conversation_summary"
    __table_args__ = (UniqueConstraint("conversation_id", name="uq_ai_conversation_summary_conversation"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)

    # 所属会话（删除会话级联删除摘要）
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("ai_conversation.id", ondelete="CASCADE"),
        nullable=False,
    )

    # 当前摘要正文
    summary_content: Mapped[str] = mapped_column(_LONG_TEXT, nullable=False, default="")
    # 每次成功提交 +1；乐观并发校验依据
    summary_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # 摘要已覆盖到的最后一条消息（位置由 (create_time, id) 排序确定）
    covered_through_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    covered_message_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary_token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    status: Mapped[str] = mapped_column(String(20), nullable=False, default=SummaryStatus.IDLE.value)

    # 当前待处理目标；只允许单调前进
    requested_through_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)

    # 任务租约（naive UTC）；过期后旧 Worker 失去写权限
    lease_owner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    last_summarized_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class AiSummaryAudit(TimestampMixin, Base):
    """摘要 Worker 每次实际执行的终态审计。

    无外键：审计不受 Conversation/Agent 删除影响；只写不查。
    shortcut: 5.6 无查询 API、无保留期清理，表会持续增长；
    补查询/保留策略时再加清理 cron 与 started_at 索引。
    """

    __tablename__ = "ai_summary_audit"
    __table_args__ = (
        UniqueConstraint("run_id", name="uq_ai_summary_audit_run_id"),
        Index("ix_ai_summary_audit_request_id", "request_id"),
        Index("ix_ai_summary_audit_conversation_id", "conversation_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    # 本次 Worker 执行的唯一标识；ARQ 重试会产生新的 run_id
    run_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    # ARQ job_id；同一 Job 的多次重试保持不变
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    conversation_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    # 关联本次写入的 ai_usage_record（正向关联；反向用 usage.request_id=summary:<run_id>）
    usage_record_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)

    status: Mapped[str] = mapped_column(String(16), nullable=False)
    # 本次执行结束后 ARQ 是否还会重试
    will_retry: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_msg: Mapped[str | None] = mapped_column(String(1000), nullable=True)

    # 版本 / 游标 / 覆盖
    version_before: Mapped[int | None] = mapped_column(Integer, nullable=True)
    version_after: Mapped[int | None] = mapped_column(Integer, nullable=True)
    covered_through_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    # 本次新增的覆盖消息数（提交成功后才有值）
    covered_message_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # 提交后的累计覆盖消息数
    total_covered_message_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    summary_token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Token / 降级 / 批次进度
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # usage.estimated：token 由本地估算而非网关返回
    degraded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    planned_batch_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completed_batch_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # 耗时：latency_ms 为整次执行；generation_latency_ms 为 generate_summary 阶段
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generation_latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # 模型快照（不建 FK；用户/Agent 维度由 ai_usage_record 承载）
    model_instance_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    model_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    provider_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    provider_code: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # UTC 生成；MySQL DATETIME 读回为 naive UTC
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
