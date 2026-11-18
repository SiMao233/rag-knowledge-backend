"""AI 对话审计管理端接口。

- 列表只返回元数据摘要，不返回正文/大型 JSON；
- 详情使用独立权限码，并写入 sys_operation_log 记录谁在何时看了哪条审计。

⚠️ 当前 sys_user 没有组织字段，持有审计权限的账号是**跨组织**可见的；
权限码默认只 seed 给超级管理员，授权给普通角色前需明确这一风险。
"""

import contextlib
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.pagination import PageResult
from app.common.response import ApiResponse, success
from app.core.database import get_db
from app.middleware.authentication import CurrentUserDep, get_current_user
from app.middleware.permission import require_permissions
from app.modules.ai.audit.schema import (
    ChatAuditDetailOut,
    ChatAuditQuery,
    ChatAuditSummaryOut,
)
from app.modules.ai.audit.service import ChatAuditService
from app.modules.ai.codes import PermissionCode
from app.modules.system.operation_log.service import OperationLogService

router = APIRouter(prefix="/audit", tags=["AI审计"], dependencies=[Depends(get_current_user)])

DbDep = Annotated[AsyncSession, Depends(get_db)]


def get_service(db: DbDep) -> ChatAuditService:
    """依赖注入工厂：创建绑定数据库会话的审计服务。"""
    return ChatAuditService(db)


ServiceDep = Annotated[ChatAuditService, Depends(get_service)]


@router.post(
    "/list",
    response_model=ApiResponse[PageResult[ChatAuditSummaryOut]],
    summary="对话审计列表",
    dependencies=[Depends(require_permissions(PermissionCode.AI_AUDIT_LIST))],
)
async def list_audit(
    query: ChatAuditQuery,
    service: ServiceDep,
) -> ApiResponse[PageResult[ChatAuditSummaryOut]]:
    """分页查询审计摘要（按 started_at 倒序）。"""
    return success(data=await service.list_records(query))


@router.get(
    "/{audit_id}",
    response_model=ApiResponse[ChatAuditDetailOut],
    summary="对话审计详情",
    dependencies=[Depends(require_permissions(PermissionCode.AI_AUDIT_DETAIL))],
)
async def audit_detail(
    audit_id: UUID,
    request: Request,
    service: ServiceDep,
    current: CurrentUserDep,
) -> ApiResponse[ChatAuditDetailOut]:
    """查询单次对话全过程；访问行为写入操作日志（失败不影响读取）。"""
    data = await service.detail(audit_id)
    peer_ip = request.client.host if request.client else None
    try:
        await OperationLogService(service.db).record(
            user=current,
            module="ai_audit",
            action="detail",
            target_id=audit_id,
            detail={"requestId": getattr(request.state, "request_id", None)},
            request=request,
            ip=peer_ip,
        )
    except Exception:  # noqa: BLE001 - 访问日志失败不影响详情返回
        with contextlib.suppress(Exception):
            await service.db.rollback()
        logger.exception("审计详情访问日志写入失败 audit_id={}", audit_id)
    return success(data=data)
