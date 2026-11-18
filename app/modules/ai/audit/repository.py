"""AI 对话审计数据访问。"""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.pagination import PageParams, PageResult, paginate
from app.common.repository import BaseRepository
from app.modules.ai.audit.model import AiChatAudit


class ChatAuditRepository(BaseRepository):
    """审计记录查询（写入由 service 用短会话完成）。"""

    def __init__(self, db: AsyncSession) -> None:
        super().__init__(db, AiChatAudit)

    async def get_by_id(self, audit_id: UUID) -> AiChatAudit | None:
        stmt = select(AiChatAudit).where(AiChatAudit.id == audit_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_page(
        self,
        params: PageParams,
        *,
        request_id: str | None = None,
        trace_id: str | None = None,
        client_request_id: str | None = None,
        conversation_id: UUID | None = None,
        agent_id: UUID | None = None,
        user_id: UUID | None = None,
        organization_id: UUID | None = None,
        status: str | None = None,
        finish_reason: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> PageResult[Any]:
        stmt = select(AiChatAudit)
        if request_id:
            stmt = stmt.where(AiChatAudit.request_id == request_id)
        if trace_id:
            stmt = stmt.where(AiChatAudit.trace_id == trace_id)
        if client_request_id:
            stmt = stmt.where(AiChatAudit.client_request_id == client_request_id)
        if conversation_id:
            stmt = stmt.where(AiChatAudit.conversation_id == conversation_id)
        if agent_id:
            stmt = stmt.where(AiChatAudit.agent_id == agent_id)
        if user_id:
            stmt = stmt.where(AiChatAudit.user_id == user_id)
        if organization_id:
            stmt = stmt.where(AiChatAudit.organization_id == organization_id)
        if status:
            stmt = stmt.where(AiChatAudit.status == status)
        if finish_reason:
            stmt = stmt.where(AiChatAudit.finish_reason == finish_reason)
        if start is not None:
            stmt = stmt.where(AiChatAudit.started_at >= start)
        if end is not None:
            stmt = stmt.where(AiChatAudit.started_at < end)
        # 稳定分页：同一时刻的记录按主键兜底排序
        stmt = stmt.order_by(AiChatAudit.started_at.desc(), AiChatAudit.id.desc())
        return await paginate(self.db, stmt, params)
