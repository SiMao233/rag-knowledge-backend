"""AI 对话审计数据模型（ai_chat_audit）。

一行代表一次对话执行（HTTP 请求或 ARQ 尝试）：
- 开始写 running，结束更新终态；进程崩溃遗留的 running 由巡检标记 abandoned；
- `status` 只表示服务端执行生命周期，不表示 SSE 传输/客户端已收到 done；
- 不建外键：会话/消息删除后审计仍可追溯；
- token/成本不在此表重复存储，通过 usage_record_id 关联 ai_usage_record。
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, Index, Integer, String, Text, UniqueConstraint, Uuid
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, TimestampMixin

# MySQL TEXT 仅 64KB；全文模式下中文正文可能超过该上限，故审计正文使用 MEDIUMTEXT
_LONG_TEXT = Text().with_variant(MEDIUMTEXT(), "mysql")


class ChatAuditStatus:
    """执行生命周期状态。"""

    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    ABANDONED = "abandoned"


class ChatAuditFinishReason:
    """终止原因（审计口径；与 SSE done.finishReason 的 stop/abstain/error 兼容并扩展）。"""

    STOP = "stop"
    ABSTAIN = "abstain"
    ERROR = "error"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    ABANDONED = "abandoned"


class ChatAuditErrorCode:
    """稳定错误码（供筛选与告警，不依赖异常文本）。"""

    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_ERROR = "LLM_ERROR"
    TOOL_ERROR = "TOOL_ERROR"
    CONFIG_ERROR = "CONFIG_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    CLIENT_CANCELLED = "CLIENT_CANCELLED"
    AUDIT_STALE = "AUDIT_STALE"
    # 上下文预算阻断：保留 ContextOverflowReason 的原始语义，不合并成 CONFIG_ERROR
    CONTEXT_CONFIG = "CONTEXT_CONFIG"
    CONTEXT_SYSTEM = "CONTEXT_SYSTEM"
    CONTEXT_INPUT = "CONTEXT_INPUT"
    CONTEXT_ACTIVE_TURN = "CONTEXT_ACTIVE_TURN"


class AiChatAudit(TimestampMixin, Base):
    """一轮对话的执行审计（追加身份信息 + 更新终态）。"""

    __tablename__ = "ai_chat_audit"
    __table_args__ = (
        # 同一 trace 的同一次执行只允许一条；ARQ 重试使用新的 attempt
        UniqueConstraint("trace_id", "attempt", name="uq_ai_chat_audit_trace_attempt"),
        # 巡检：status='running' 且 started_at 超时
        Index("ix_ai_chat_audit_status_started_at", "status", "started_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)

    # ---- 关联标识 ----
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # trace_id 的查询由唯一索引 (trace_id, attempt) 的前缀覆盖，无需单独索引
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # 客户端传入，仅作对账参考，不可信
    client_request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    conversation_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    user_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    assistant_message_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    usage_record_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)

    # ---- 维度快照（不建 FK）----
    agent_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    agent_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    user_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    username: Mapped[str | None] = mapped_column(String(50), nullable=True)
    organization_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    model_instance_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    provider_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    provider_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    call_type: Mapped[str] = mapped_column(String(16), nullable=False, default="chat")

    # ---- 生命周期 ----
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=ChatAuditStatus.RUNNING)
    finish_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_msg: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC), index=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # ---- 指标 ----
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    thinking_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_call_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tool_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # ---- 正文与诊断快照（受 AI_AUDIT_CONTENT_MODE 控制）----
    content_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="summary")
    user_input: Mapped[str | None] = mapped_column(_LONG_TEXT, nullable=True)
    answer: Mapped[str | None] = mapped_column(_LONG_TEXT, nullable=True)
    reasoning: Mapped[str | None] = mapped_column(_LONG_TEXT, nullable=True)
    prompt_snapshot: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    steps: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)

    # ---- 请求上下文 ----
    ip: Mapped[str | None] = mapped_column(String(50), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(255), nullable=True)
