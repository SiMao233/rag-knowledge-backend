"""AI 对话审计的请求 / 响应模型（JSON 出入参统一 camelCase）。"""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from pydantic import Field

from app.common.schema import ApiInModel, ApiOutModel, UtcDateTime


class ChatAuditQuery(ApiInModel):
    """审计列表查询。"""

    page: int = Field(default=1, ge=1, description="页码（从 1 开始）")
    pageSize: int = Field(default=20, ge=1, le=100, description="每页条数")
    request_id: str | None = Field(default=None, description="业务请求 ID")
    trace_id: str | None = Field(default=None, description="执行链路 ID")
    client_request_id: str | None = Field(default=None, description="客户端请求 ID")
    conversation_id: UUID | None = Field(default=None, description="会话 ID")
    agent_id: UUID | None = Field(default=None, description="Agent ID")
    user_id: UUID | None = Field(default=None, description="用户 ID")
    organization_id: UUID | None = Field(default=None, description="组织 ID")
    status: str | None = Field(default=None, description="生命周期状态")
    finish_reason: str | None = Field(default=None, description="终止原因")
    start_time: datetime | None = Field(default=None, description="开始时间（UTC ISO，含）")
    end_time: datetime | None = Field(default=None, description="结束时间（UTC ISO，不含）")


class ChatAuditSummaryOut(ApiOutModel):
    """列表摘要：不含正文、steps 等大型 JSON。"""

    id: UUID
    request_id: str
    trace_id: str
    client_request_id: str | None = None
    attempt: int
    conversation_id: UUID | None = None
    agent_id: UUID | None = None
    agent_name: str | None = None
    user_id: UUID | None = None
    username: str | None = None
    organization_id: UUID | None = None
    model_code: str | None = None
    call_type: str
    status: str
    finish_reason: str | None = None
    error_code: str | None = None
    started_at: UtcDateTime
    finished_at: UtcDateTime | None = None
    latency_ms: int | None = None
    ttft_ms: int | None = None
    hit_count: int = 0
    tool_count: int = 0
    model_call_count: int = 0


class ChatAuditContentOut(ApiOutModel):
    """详情正文 / 诊断快照（受内容模式控制；off 时正文为 null，仍保留哈希/长度元数据）。"""

    system_prompt_sha256: str | None = None
    system_prompt_len: int | None = None
    user_input: str | None = None
    answer: str | None = None
    reasoning: str | None = None
    system_prompt: str | None = None
    rewrite: dict | None = None
    retrieval: dict | None = None
    steps: list[dict] | None = None
    truncated: bool = False


class ChatAuditUsageOut(ApiOutModel):
    """关联的用量快照（来自 ai_usage_record，不在审计表重复存储）。"""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_price: Decimal | None = None
    output_price: Decimal | None = None
    total_cost: Decimal | None = None
    latency_ms: int | None = None
    status: int = 1


class ChatAuditDetailOut(ChatAuditSummaryOut):
    """详情：摘要 + 错误信息 + 正文快照 + 关联用量。"""

    error_msg: str | None = None
    thinking_ms: int | None = None
    ip: str | None = None
    user_agent: str | None = None
    content_mode: str
    content: ChatAuditContentOut | None = None
    usage: ChatAuditUsageOut | None = None
