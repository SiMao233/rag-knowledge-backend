"""AI 会话 Pydantic Schema：会话与消息的请求 / 响应模型。"""

from uuid import UUID

from pydantic import ConfigDict, Field

from app.common.schema import ApiInModel, ApiOutModel, HexUUID, UtcDateTime
from app.modules.ai.steps import AiStepOut


class ConversationCreate(ApiInModel):
    """创建会话入参。"""

    agent_id: UUID = Field(description="Agent ID")
    title: str | None = Field(default=None, max_length=255, description="会话标题（默认取首条消息）")


class ConversationRename(ApiInModel):
    """修改会话名称入参。"""

    title: str = Field(min_length=1, max_length=255, description="会话标题")


class ConversationOut(ApiOutModel):
    """会话出参。"""

    model_config = ConfigDict(from_attributes=True)

    id: HexUUID
    agent_id: HexUUID
    user_id: HexUUID | None = None
    title: str
    status: str
    create_time: UtcDateTime
    update_time: UtcDateTime

class ConversationQuery(ApiInModel):
    """会话分页查询。"""

    page: int = Field(default=1, ge=1, description="页码（从 1 开始）")
    pageSize: int = Field(default=20, ge=10, le=100, description="每页条数")
    agent_id: UUID | None = Field(default=None, description="按 Agent 筛选")


class MessageOut(ApiOutModel):
    """会话消息出参。"""

    model_config = ConfigDict(from_attributes=True)

    id: HexUUID
    conversation_id: HexUUID
    role: str
    content: str
    reasoning: str | None = None
    # 思考 / 检索 / 工具**统一时间线**（读时派生，不落库）：
    # kind=thinking 的条目用 start/end 引用上面的 reasoning 区间，其余为动作条目
    steps: list[AiStepOut] | None = None
    # 思考耗时（毫秒；无推理内容时为 null）与首字节耗时（毫秒）
    thinking_ms: int | None = None
    ttft_ms: int | None = None
    create_time: UtcDateTime
