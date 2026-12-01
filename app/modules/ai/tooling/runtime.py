"""工具运行时：请求级上下文 + `create_agent` 中间件。

与 `registry.py` 的分工：本模块只管「运行期要用的东西」，不放任何工具元数据。

- `ToolContext`：请求级纯数据（当前用户 / Agent）。由 chat 层通过 `build_tools()` 的**闭包**
  注入工具，与已有的 `config` / `cited` 注入是同一范式 —— 不引入新机制、不依赖
  langchain 的运行时注入 API（`ToolRuntime` 那条路在当前版本另有 schema 生成坑）。
- `build_agent_middleware(config)`：**仅当 Agent 启用了 `business_data_query`** 时才返回中间件，
  未启用的 Agent 拿到空列表 → `create_agent` 行为与改造前逐字一致（零中间件）。

中间件职责（两个，都不改 SSE 协议）：
1. 调用次数上限：只约束 `business_data_query`，RAG 等其它工具不受影响；
2. 工具异常语义：把「预期内的基础设施异常」（超时 / 数据库异常）转成固定文案回给模型，
   让模型能如实告知用户「暂时查不了」而不是把异常抛到 SSE（那会变成一条 error 事件）。
   **固定文案不含原始异常信息**（库名 / 连接串 / SQL 片段绝不外泄）。
"""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.modules.ai.tooling.registry import BUSINESS_DATA_QUERY_TOOL

# 工具异常兜底文案（给模型看，可被模型转述给用户）
TOOL_ERROR_TEXT = (
    "业务数据查询暂时不可用（超时或数据库异常）。"
    "请如实告知用户稍后重试，不要用其它方式估算或推测数字。"
)

TOOL_BUDGET_EXHAUSTED_TEXT = "（工具结果预算已用尽）"
TOOL_CALL_LIMIT_TEXT = "工具调用次数已达上限，请直接基于现有信息回答。"


@dataclass(frozen=True)
class ToolCommit:
    """一次工具结果提交的实际文本与 Token 统计。"""

    text: str
    tokens: int
    truncated: bool
    remaining_tokens: int


class ToolBudgetCounter:
    """每个 Agent Run 独立的工具结果累计预算。"""

    def __init__(self, max_result_tokens: int, count_text: Callable[[str], int]) -> None:
        self.max_result_tokens = max(0, max_result_tokens)
        self._count_text = count_text
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used_tokens(self) -> int:
        with self._lock:
            return self._used

    def commit(self, text: str) -> ToolCommit:
        """锁内完成预算计算、截断、复算与计数；只提交实际保留文本。"""
        with self._lock:
            remaining = max(0, self.max_result_tokens - self._used)
            if not text:
                return ToolCommit("", 0, False, remaining)

            original_tokens = self._count_text(text)
            if original_tokens <= remaining:
                self._used += original_tokens
                return ToolCommit(text, original_tokens, False, remaining - original_tokens)

            low, high = 1, len(text)
            best: tuple[str, int] | None = None
            while low <= high:
                mid = (low + high) // 2
                candidate = text[:mid] + ("…" if mid < len(text) else "")
                tokens = self._count_text(candidate)
                if tokens <= remaining:
                    best = (candidate, tokens)
                    low = mid + 1
                else:
                    high = mid - 1

            if best is not None:
                self._used += best[1]
                return ToolCommit(best[0], best[1], True, remaining - best[1])

            marker_tokens = self._count_text(TOOL_BUDGET_EXHAUSTED_TEXT)
            if marker_tokens <= remaining:
                self._used += marker_tokens
                return ToolCommit(
                    TOOL_BUDGET_EXHAUSTED_TEXT,
                    marker_tokens,
                    True,
                    remaining - marker_tokens,
                )
            return ToolCommit("", 0, True, remaining)


def _truncate_chars(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1] + "…"


class ToolOutputBudgetMiddleware(AgentMiddleware):
    """截断字符串 ToolMessage，并提交累计结果 Token 预算。"""

    def __init__(self, max_output_chars: int, counter: ToolBudgetCounter) -> None:
        super().__init__()
        self.max_output_chars = max(0, max_output_chars)
        self.counter = counter

    def _limit(self, result: Any) -> Any:
        if not isinstance(result, ToolMessage) or not isinstance(result.content, str):
            # shortcut: 只处理字符串 content；多模态内容与 Command 由 Guard 兜底。
            return result
        text = _truncate_chars(result.content, self.max_output_chars)
        committed = self.counter.commit(text)
        if committed.truncated:
            logger.bind(event="ai_tool.output_budget").info(
                "工具结果预算 original_chars={} kept_chars={} tokens={} "
                "remaining_tokens={}",
                len(result.content),
                len(committed.text),
                committed.tokens,
                committed.remaining_tokens,
            )
            logger.bind(event="ai_tool.output_budget.detail").debug(
                "工具结果截断明细 original={!r} kept={!r}",
                result.content,
                committed.text,
            )
        if committed.text == result.content:
            return result
        return result.model_copy(update={"content": committed.text})

    def wrap_tool_call(self, request, handler):
        return self._limit(handler(request))

    async def awrap_tool_call(self, request, handler):
        return self._limit(await handler(request))


class ToolCallCountMiddleware(AgentMiddleware):
    """wrap_tool_call 级调用次数限制（替代 after_model 的 synthetic ToolMessage）。"""

    def __init__(
        self,
        global_limit: int,
        per_tool_limits: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.global_limit = max(0, global_limit)
        self.per_tool_limits = dict(per_tool_limits or {})
        self._total = 0
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _reserve(self, name: str | None) -> bool:
        with self._lock:
            if self._total >= self.global_limit:
                return False
            if (
                name
                and name in self.per_tool_limits
                and self._counts.get(name, 0) >= self.per_tool_limits[name]
            ):
                return False
            self._total += 1
            if name:
                self._counts[name] = self._counts.get(name, 0) + 1
            return True

    def _blocked(self, request) -> ToolMessage:
        call = request.tool_call or {}
        return ToolMessage(
            content=TOOL_CALL_LIMIT_TEXT,
            tool_call_id=str(call.get("id") or ""),
            name=call.get("name"),
            status="error",
        )

    def wrap_tool_call(self, request, handler):
        if not self._reserve(request.tool_call.get("name")):
            return self._blocked(request)
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        if not self._reserve(request.tool_call.get("name")):
            return self._blocked(request)
        return await handler(request)


def build_tool_budget_middleware(
    *,
    max_output_chars: int,
    max_result_tokens: int,
    max_tool_calls: int,
    count_text: Callable[[str], int],
    per_tool_limits: Mapping[str, int] | None = None,
) -> list[Any]:
    """输出预算在外层，调用次数限制在内层；error 中间件由调用方继续内嵌。"""
    counter = ToolBudgetCounter(max_result_tokens, count_text)
    return [
        ToolOutputBudgetMiddleware(max_output_chars, counter),
        ToolCallCountMiddleware(max_tool_calls, per_tool_limits),
    ]


@dataclass(frozen=True)
class ToolContext:
    """请求级工具上下文（只放纯数据，不含 ORM 对象与数据库会话）。"""

    user_id: UUID | None = None
    agent_id: UUID | None = None


def _safe_tool_error(exc: Exception, request: Any) -> str | None:
    """预期内的基础设施异常 → 固定文案；其余异常返回 `None`（保持原样上抛，行为不变）。"""
    if isinstance(exc, (TimeoutError, SQLAlchemyError)):
        return TOOL_ERROR_TEXT
    return None


async def _safe_tool_error_async(exc: Exception, request: Any) -> str | None:
    """异步路径的事件处理器（`ainvoke` / `astream` 都走这里）。"""
    return _safe_tool_error(exc, request)


def build_agent_middleware(
    config: dict | None, *, include_tool_limit: bool = True
) -> list[Any]:
    """按 Agent 配置返回中间件列表（未启用数据查询工具时返回空列表）。

    延迟导入 langchain：与 chat 层 `from langchain.agents import create_agent` 同一考虑，
    避免在模块导入期拉起 `langchain.agents`。
    `include_tool_limit=False` 时只保留异常兜底，供新预算栈接管调用次数限制。
    """
    enabled = {name for name in ((config or {}).get("tools") or []) if name}
    if BUSINESS_DATA_QUERY_TOOL not in enabled:
        return []

    from langchain.agents.middleware import ToolCallLimitMiddleware, ToolErrorMiddleware

    settings = get_settings()
    middleware: list[Any] = []
    if include_tool_limit:
        # run_limit 只统计本工具调用次数；超限后该工具被屏蔽，模型仍可继续作答
        middleware.append(
            ToolCallLimitMiddleware(
                tool_name=BUSINESS_DATA_QUERY_TOOL,
                run_limit=settings.analytics_max_tool_calls,
                exit_behavior="continue",
            )
        )
    middleware.append(
        ToolErrorMiddleware(on_error=_safe_tool_error, aon_error=_safe_tool_error_async)
    )
    return middleware
