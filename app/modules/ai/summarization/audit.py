"""摘要运行审计与用量旁路写入。

两者都是 best-effort：独立短会话、取消屏蔽 + 超时，失败只记日志，绝不影响
摘要主流程；也不记录摘要正文或原始消息。
"""

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import anyio
from anyio import CancelScope
from loguru import logger
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.core.database import AsyncSessionLocal
from app.modules.ai.summarization.model import AiSummaryAudit


@dataclass(slots=True)
class SummaryAuditPayload:
    """一次 Worker 实际执行的终态审计数据。"""

    run_id: UUID
    conversation_id: UUID
    status: str
    started_at: datetime
    will_retry: bool
    attempt: int = 1
    request_id: str | None = None
    usage_record_id: UUID | None = None
    error_code: str | None = None
    error_msg: str | None = None
    version_before: int | None = None
    version_after: int | None = None
    covered_through_message_id: UUID | None = None
    covered_message_count: int | None = None
    total_covered_message_count: int | None = None
    summary_token_count: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    degraded: bool = False
    planned_batch_count: int | None = None
    completed_batch_count: int = 0
    latency_ms: int | None = None
    generation_latency_ms: int | None = None
    model_instance_id: UUID | None = None
    model_code: str | None = None
    provider_id: UUID | None = None
    provider_code: str | None = None


async def record_summary_audit(payload: SummaryAuditPayload) -> UUID | None:
    """写入一条摘要终态审计；返回行 id，失败返回 None。"""
    try:
        row = AiSummaryAudit(id=uuid4(), **asdict(payload))
        # shield 在外、timeout 在内：外部取消不吞审计，超时仍生效
        with CancelScope(shield=True):
            with anyio.fail_after(get_settings().ai_summary_audit_timeout_ms / 1000):
                async with AsyncSessionLocal() as db:
                    db.add(row)
                    await db.commit()
        return row.id
    except IntegrityError:
        # run_id 唯一约束：重复写入不重试、不覆盖
        logger.bind(
            event="ai_summary.audit_duplicate",
            conversation_id=payload.conversation_id,
            run_id=payload.run_id,
        ).warning("摘要审计重复写入，已忽略 conversation={}", payload.conversation_id)
        return None
    except Exception:  # noqa: BLE001 - 旁路能力
        logger.bind(
            event="ai_summary.audit_failed",
            conversation_id=payload.conversation_id,
            run_id=payload.run_id,
        ).exception("摘要审计落库失败 conversation={}", payload.conversation_id)
        return None


async def record_summary_usage(**fields: Any) -> UUID | None:
    """摘要 LLM 用量写入 ai_usage_record；复用 Chat 的统一出口。

    延迟导入：避免把 chat.stream 的 LangChain 依赖带到 Worker 模块导入期，
    同时保持现有测试对 ``stream.persist_usage`` 的 monkeypatch 点不变。
    """
    try:
        from app.modules.ai.chat.stream import persist_usage

        with CancelScope(shield=True):
            with anyio.fail_after(get_settings().ai_summary_audit_timeout_ms / 1000):
                return await persist_usage(**fields)
    except Exception:  # noqa: BLE001 - persist_usage 内部已记日志，这里只兜超时
        logger.bind(
            event="ai_summary.usage_failed",
            conversation_id=fields.get("conversation_id"),
            request_id=fields.get("request_id"),
        ).exception("摘要用量落库失败或超时")
        return None
