"""AI 对话审计：生命周期写入 + 管理端查询。

审计是旁路能力：开始/结束写入失败都只记日志，绝不影响聊天主流程；
开始写 running、结束更新终态，崩溃遗留由巡检标记 abandoned。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import anyio
import httpx
from loguru import logger
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.enums import UsageCallType
from app.common.pagination import PageParams, PageResult
from app.core.config import get_settings
from app.core.database import AsyncSessionLocal
from app.core.exceptions import NotFoundError
from app.modules.ai.audit.content import (
    sanitize_text,
    text_limit,
)
from app.modules.ai.audit.model import (
    AiChatAudit,
    ChatAuditErrorCode,
    ChatAuditFinishReason,
    ChatAuditStatus,
)
from app.modules.ai.audit.repository import ChatAuditRepository
from app.modules.ai.audit.schema import (
    ChatAuditContentOut,
    ChatAuditDetailOut,
    ChatAuditQuery,
    ChatAuditSummaryOut,
    ChatAuditUsageOut,
)
from app.modules.usage.model import AiUsageRecord

if TYPE_CHECKING:
    from app.modules.ai.chat.runtime import ChatStreamContext


@dataclass
class ChatAuditPayload:
    """一轮对话的审计快照：开始时填身份信息，结束时补齐结果。"""

    request_id: str
    trace_id: str
    content_mode: str
    started_at: datetime
    client_request_id: str | None = None
    attempt: int = 1
    conversation_id: UUID | None = None
    user_message_id: UUID | None = None
    assistant_message_id: UUID | None = None
    usage_record_id: UUID | None = None
    agent_id: UUID | None = None
    agent_name: str | None = None
    user_id: UUID | None = None
    username: str | None = None
    organization_id: UUID | None = None
    model_instance_id: UUID | None = None
    provider_id: UUID | None = None
    provider_code: str | None = None
    model_code: str | None = None
    call_type: str = UsageCallType.CHAT.value
    ip: str | None = None
    user_agent: str | None = None
    user_input: str | None = None

    # 结果（开始写 running 时保持默认）
    audit_id: UUID | None = None
    status: str = ChatAuditStatus.RUNNING
    finish_reason: str | None = None
    error_code: str | None = None
    error_msg: str | None = None
    finished_at: datetime | None = None
    latency_ms: int | None = None
    ttft_ms: int | None = None
    thinking_ms: int | None = None
    model_call_count: int = 0
    tool_count: int = 0
    hit_count: int = 0
    answer: str | None = None
    reasoning: str | None = None
    reasoning_len: int | None = None
    prompt_snapshot: dict | None = None
    steps: list[dict] | None = None

    @classmethod
    def from_context(cls, ctx: ChatStreamContext) -> ChatAuditPayload:
        """从流式预检上下文还原 payload（用于结束收尾）。"""
        return cls(
            request_id=ctx.request_id or uuid4().hex,
            trace_id=ctx.trace_id or ctx.request_id or uuid4().hex,
            client_request_id=ctx.client_request_id,
            attempt=ctx.attempt,
            conversation_id=ctx.conv_id,
            user_message_id=ctx.user_message_id,
            agent_id=ctx.agent_id,
            agent_name=ctx.agent_name,
            user_id=ctx.user_id,
            username=ctx.username,
            organization_id=ctx.organization_id,
            model_instance_id=ctx.model_instance_id,
            provider_id=ctx.provider_id,
            provider_code=ctx.provider_code,
            model_code=ctx.model_code,
            call_type=(
                UsageCallType.TOOL.value
                if ctx.config.get("tools")
                else UsageCallType.CHAT.value
            ),
            ip=ctx.ip,
            user_agent=ctx.user_agent,
            user_input=ctx.user_input,
            content_mode=ctx.content_mode,
            started_at=ctx.started_at_wall,
            audit_id=ctx.audit_id,
        )

    def _start_values(self) -> dict[str, Any]:
        """开始写入的字段（身份 + 输入，不包含结果）。"""
        user_input, _ = sanitize_text(
            self.user_input,
            mode=self.content_mode,
            limit=text_limit(self.content_mode),
        )
        return {
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "client_request_id": self.client_request_id,
            "attempt": self.attempt,
            "conversation_id": self.conversation_id,
            "user_message_id": self.user_message_id,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "user_id": self.user_id,
            "username": self.username,
            "organization_id": self.organization_id,
            "model_instance_id": self.model_instance_id,
            "provider_id": self.provider_id,
            "provider_code": self.provider_code,
            "model_code": self.model_code,
            "call_type": self.call_type,
            "status": ChatAuditStatus.RUNNING,
            "started_at": self.started_at,
            "content_mode": self.content_mode,
            "user_input": user_input,
            "ip": self.ip,
            "user_agent": self.user_agent,
        }

    def apply_result(
        self,
        *,
        status: str,
        finish_reason: str,
        error_code: str | None = None,
        error_msg: str | None = None,
        answer: str | None = None,
        reasoning: str | None = None,
        latency_ms: int | None = None,
        ttft_ms: int | None = None,
        thinking_ms: int | None = None,
        model_call_count: int = 0,
        tool_count: int = 0,
        hit_count: int = 0,
        prompt_snapshot: dict | None = None,
        steps: list[dict] | None = None,
        assistant_message_id: UUID | None = None,
        usage_record_id: UUID | None = None,
    ) -> None:
        """补齐终态；正文按内容模式脱敏/截断，错误信息始终脱敏。"""
        settings = get_settings()
        limit = text_limit(self.content_mode)
        self.status = status
        self.finish_reason = finish_reason
        self.error_code = error_code
        self.error_msg, _ = sanitize_text(error_msg, mode="summary", limit=1000)
        self.finished_at = datetime.now(UTC)
        self.latency_ms = latency_ms
        self.ttft_ms = ttft_ms
        self.thinking_ms = thinking_ms
        self.model_call_count = model_call_count
        self.tool_count = tool_count
        self.hit_count = hit_count
        self.answer, _ = sanitize_text(answer, mode=self.content_mode, limit=limit)
        self.reasoning_len = len(reasoning or "")
        # summary 只保留诊断信息；原始推理仅在 full + 显式开关下保存
        if settings.ai_audit_store_reasoning and self.content_mode == "full":
            self.reasoning, _ = sanitize_text(
                reasoning, mode=self.content_mode, limit=limit
            )
        else:
            self.reasoning = None
        self.prompt_snapshot = prompt_snapshot
        self.steps = steps
        self.assistant_message_id = assistant_message_id
        self.usage_record_id = usage_record_id

    def _result_values(self) -> dict[str, Any]:
        return {
            # SSE 路径的用户名由 HTTP 依赖在预检后补填，结束更新时带回
            "username": self.username,
            "status": self.status,
            "finish_reason": self.finish_reason,
            "error_code": self.error_code,
            "error_msg": self.error_msg,
            "finished_at": self.finished_at,
            "latency_ms": self.latency_ms,
            "ttft_ms": self.ttft_ms,
            "thinking_ms": self.thinking_ms,
            "model_call_count": self.model_call_count,
            "tool_count": self.tool_count,
            "hit_count": self.hit_count,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "prompt_snapshot": self.prompt_snapshot,
            "steps": self.steps,
            "assistant_message_id": self.assistant_message_id,
            "usage_record_id": self.usage_record_id,
        }


async def start_turn(payload: ChatAuditPayload) -> UUID | None:
    """开始一轮对话的审计记录；失败只记日志并返回 None（聊天继续）。"""
    settings = get_settings()
    if not settings.ai_audit_enabled:
        return None
    audit_id = uuid4()
    try:
        with anyio.fail_after(settings.ai_audit_start_timeout_ms / 1000):
            # 独立短会话：审计失败（含事务回滚）不得影响请求级会话
            async with AsyncSessionLocal() as db:
                db.add(AiChatAudit(id=audit_id, **payload._start_values()))
                await db.commit()
        payload.audit_id = audit_id
        return audit_id
    except IntegrityError:
        # 同一 (trace_id, attempt) 重复投递：复用已存在的记录，避免重复行
        try:
            async with AsyncSessionLocal() as db:
                existing = (
                    await db.execute(
                        select(AiChatAudit.id).where(
                            AiChatAudit.trace_id == payload.trace_id,
                            AiChatAudit.attempt == payload.attempt,
                        )
                    )
                ).scalar_one_or_none()
            if existing is not None:
                payload.audit_id = existing
                return existing
            logger.bind(
                event="ai_audit.start_duplicate",
                request_id=payload.request_id,
                trace_id=payload.trace_id,
                attempt=payload.attempt,
            ).warning(
                "审计记录唯一键冲突且未找到已有记录 request_id={}", payload.request_id
            )
            return None
        except Exception:  # noqa: BLE001 - 审计是旁路能力
            logger.exception("审计重复键恢复失败 request_id={}", payload.request_id)
            return None
    except Exception:  # noqa: BLE001 - 审计是旁路能力
        payload.audit_id = None
        logger.bind(
            event="ai_audit.start_failed",
            request_id=payload.request_id,
            trace_id=payload.trace_id,
        ).exception("审计开始记录写入失败 request_id={}", payload.request_id)
        return None


async def finish_turn(payload: ChatAuditPayload) -> bool:
    """更新终态；没有 running 记录时降级为结束补写。失败只记日志。"""
    settings = get_settings()
    if not settings.ai_audit_enabled:
        return False
    if payload.finished_at is None:
        payload.finished_at = datetime.now(UTC)
    try:
        with anyio.fail_after(settings.ai_audit_finish_timeout_ms / 1000):
            async with AsyncSessionLocal() as db:
                if payload.audit_id is not None:
                    stmt = (
                        update(AiChatAudit)
                        .where(
                            AiChatAudit.id == payload.audit_id,
                            AiChatAudit.status == ChatAuditStatus.RUNNING,
                        )
                        .values(**payload._result_values())
                    )
                    result = await db.execute(stmt)
                    await db.commit()
                    if (result.rowcount or 0) == 0:
                        logger.bind(
                            event="ai_audit.duplicate_finalize",
                            request_id=payload.request_id,
                            trace_id=payload.trace_id,
                        ).warning("审计终态已存在，跳过重复更新 request_id={}", payload.request_id)
                        return False
                    return True

                # 开始时写失败（或审计关闭后重开）：结束时补写完整终态
                values = {**payload._start_values(), **payload._result_values()}
                row = AiChatAudit(id=uuid4(), **values)
                db.add(row)
                await db.commit()
                payload.audit_id = row.id
                return True
    except Exception:  # noqa: BLE001 - 审计是旁路能力
        logger.bind(
            event="ai_audit.finish_failed",
            request_id=payload.request_id,
            trace_id=payload.trace_id,
        ).exception("审计终态写入失败 request_id={}", payload.request_id)
        return False


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True
    return "timeout" in type(exc).__name__.lower()


def classify_exception(exc: BaseException) -> tuple[str, str, str]:
    """把异常映射为 (status, finish_reason, error_code)。"""
    # 延迟导入：避免 audit 与 chat.context 在模块初始化阶段形成依赖环
    from app.modules.ai.chat.context.guard import ContextOverflowError
    from app.modules.ai.chat.context.types import ContextOverflowReason

    if isinstance(exc, ContextOverflowError):
        code = {
            ContextOverflowReason.CONFIG: ChatAuditErrorCode.CONTEXT_CONFIG,
            ContextOverflowReason.SYSTEM: ChatAuditErrorCode.CONTEXT_SYSTEM,
            ContextOverflowReason.INPUT: ChatAuditErrorCode.CONTEXT_INPUT,
            ContextOverflowReason.ACTIVE_TURN: ChatAuditErrorCode.CONTEXT_ACTIVE_TURN,
        }[exc.reason]
        return ChatAuditStatus.FAILED, ChatAuditFinishReason.ERROR, code

    if _is_timeout(exc):
        return (
            ChatAuditStatus.TIMEOUT,
            ChatAuditFinishReason.TIMEOUT,
            ChatAuditErrorCode.LLM_TIMEOUT,
        )
    identity = f"{type(exc).__module__} {type(exc).__name__}".lower()
    if "tool" in identity:
        return (
            ChatAuditStatus.FAILED,
            ChatAuditFinishReason.ERROR,
            ChatAuditErrorCode.TOOL_ERROR,
        )
    return (
        ChatAuditStatus.FAILED,
        ChatAuditFinishReason.ERROR,
        ChatAuditErrorCode.LLM_ERROR,
    )


class ChatAuditService:
    """管理端查询：列表只返回摘要，详情返回快照与关联用量。"""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.repo = ChatAuditRepository(db)

    async def list_records(self, query: ChatAuditQuery) -> PageResult[ChatAuditSummaryOut]:
        start = _to_utc(query.start_time)
        end = _to_utc(query.end_time)
        page = await self.repo.list_page(
            PageParams(page=query.page, pageSize=query.pageSize),
            request_id=query.request_id,
            trace_id=query.trace_id,
            client_request_id=query.client_request_id,
            conversation_id=query.conversation_id,
            agent_id=query.agent_id,
            user_id=query.user_id,
            organization_id=query.organization_id,
            status=query.status,
            finish_reason=query.finish_reason,
            start=start,
            end=end,
        )
        return PageResult(
            list=[ChatAuditSummaryOut.model_validate(item) for item in page.list],
            total=page.total,
            page=page.page,
            pageSize=page.pageSize,
        )

    async def detail(self, audit_id: UUID) -> ChatAuditDetailOut:
        row = await self.repo.get_by_id(audit_id)
        if row is None:
            raise NotFoundError("审计记录不存在")

        usage = (
            await self.db.get(AiUsageRecord, row.usage_record_id)
            if row.usage_record_id
            else None
        )
        snapshot = row.prompt_snapshot or {}
        # off 模式也返回元数据（哈希/长度/检索 ID/步骤状态），只是正文列为 null
        content = ChatAuditContentOut(
            system_prompt_sha256=snapshot.get("system_prompt_sha256"),
            system_prompt_len=snapshot.get("system_prompt_len"),
            user_input=row.user_input,
            answer=row.answer,
            reasoning=row.reasoning,
            system_prompt=snapshot.get("system_prompt"),
            rewrite=snapshot.get("rewrite"),
            retrieval=snapshot.get("retrieval"),
            steps=row.steps,
            truncated=bool(snapshot.get("truncated")),
        )

        summary = ChatAuditSummaryOut.model_validate(row).model_dump()
        return ChatAuditDetailOut(
            **summary,
            error_msg=row.error_msg,
            thinking_ms=row.thinking_ms,
            ip=row.ip,
            user_agent=row.user_agent,
            content_mode=row.content_mode,
            content=content,
            usage=ChatAuditUsageOut.model_validate(usage) if usage else None,
        )


def _to_utc(moment: datetime | None) -> datetime | None:
    """查询时间统一转 UTC；naive 时间按 UTC 处理（与库内存储口径一致）。"""
    if moment is None:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


async def reconcile_stale() -> int:
    """把超时未结束的 running 记录标记为 abandoned（进程崩溃兜底）。"""
    settings = get_settings()
    cutoff = datetime.now(UTC) - timedelta(minutes=settings.ai_audit_stale_minutes)
    async with AsyncSessionLocal() as db:
        ids = (
            await db.execute(
                select(AiChatAudit.id)
                .where(
                    AiChatAudit.status == ChatAuditStatus.RUNNING,
                    AiChatAudit.started_at < cutoff,
                )
                .order_by(AiChatAudit.started_at)
                .limit(settings.ai_audit_cleanup_batch)
            )
        ).scalars().all()
        if not ids:
            count = 0
        else:
            result = await db.execute(
                update(AiChatAudit)
                .where(
                    AiChatAudit.id.in_(ids),
                    # 查询后到更新前可能刚好完成；只处理仍是 running 的超时记录
                    AiChatAudit.status == ChatAuditStatus.RUNNING,
                    AiChatAudit.started_at < cutoff,
                )
                .values(
                    status=ChatAuditStatus.ABANDONED,
                    finish_reason=ChatAuditFinishReason.ABANDONED,
                    error_code=ChatAuditErrorCode.AUDIT_STALE,
                    error_msg="审计记录超过预期执行时长，已标记为遗留",
                    finished_at=datetime.now(UTC),
                )
            )
            await db.commit()
            count = result.rowcount or 0
    logger.bind(event="ai_audit.reconcile", abandoned=count).info(
        "审计遗留记录巡检完成 abandoned={}", count
    )
    return count


async def cleanup_expired() -> int:
    """按 started_at 批量删除过期审计记录；单次批次数有上限。"""
    settings = get_settings()
    cutoff = datetime.now(UTC) - timedelta(days=settings.ai_audit_retention_days)
    deleted = 0
    batches = 0
    async with AsyncSessionLocal() as db:
        for _ in range(settings.ai_audit_cleanup_max_batches):
            # MySQL 支持 DELETE ... LIMIT，但 SQLAlchemy 的 Delete 不暴露 order_by/limit；
            # 先取一批主键再按主键删除，语义相同且可移植。
            ids = (
                await db.execute(
                    select(AiChatAudit.id)
                    .where(AiChatAudit.started_at < cutoff)
                    .order_by(AiChatAudit.started_at)
                    .limit(settings.ai_audit_cleanup_batch)
                )
            ).scalars().all()
            if not ids:
                break
            result = await db.execute(delete(AiChatAudit).where(AiChatAudit.id.in_(ids)))
            await db.commit()
            count = result.rowcount or 0
            deleted += count
            batches += 1
            if len(ids) < settings.ai_audit_cleanup_batch:
                break
    capped = batches >= settings.ai_audit_cleanup_max_batches
    logger.bind(
        event="ai_audit.cleanup",
        deleted=deleted,
        batches=batches,
        capped=capped,
        retention_days=settings.ai_audit_retention_days,
    ).info("审计清理完成 deleted={} batches={} capped={}", deleted, batches, capped)
    return deleted
