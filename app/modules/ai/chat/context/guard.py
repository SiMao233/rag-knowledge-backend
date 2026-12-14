"""每次 ModelRequest 的上下文安全 Guard。

当前 Run 边界由 `before_agent` 捕获到 `context_run_start`，不使用“最后一个
HumanMessage”猜测边界。只有边界之前、且工具调用链完整的 Turn 才允许裁剪。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from loguru import logger

from app.core.exceptions import AppError
from app.modules.ai.chat.context.estimator import (
    MESSAGE_OVERHEAD_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    TokenCounter,
    default_token_counter,
)
from app.modules.ai.chat.context.types import ContextOverflowReason, ContextPolicy
from app.modules.ai.summary_context import SUMMARY_HISTORY_MARKER


class ContextBudgetState(AgentState[Any]):
    """Middleware 状态：记录本次 Run 开始时的消息数量。"""

    context_run_start: NotRequired[int]


@dataclass(frozen=True)
class ModelRequestBudget:
    """一次 ModelRequest 的最终安全检查结果。"""

    messages: list[BaseMessage]
    system_tokens: int
    message_tokens: int
    tool_schema_tokens: int
    protocol_tokens: int
    estimated_input_tokens: int
    input_limit_tokens: int
    over_by_tokens: int
    run_start_index: int | None
    active_turn_messages: int
    trimmed_messages: int
    trimmed_turns: int
    overflow_reason: ContextOverflowReason | None = None

    @property
    def overflow(self) -> bool:
        return self.overflow_reason is not None

    def as_dict(self) -> dict[str, Any]:
        """审计用统计；不包含消息正文。"""
        return {
            "system_tokens": self.system_tokens,
            "message_tokens": self.message_tokens,
            "tool_schema_tokens": self.tool_schema_tokens,
            "protocol_tokens": self.protocol_tokens,
            "estimated_input_tokens": self.estimated_input_tokens,
            "input_limit_tokens": self.input_limit_tokens,
            "over_by_tokens": self.over_by_tokens,
            "run_start_index": self.run_start_index,
            "active_turn_messages": self.active_turn_messages,
            "trimmed_messages": self.trimmed_messages,
            "trimmed_turns": self.trimmed_turns,
            "overflow_reason": (
                self.overflow_reason.value if self.overflow_reason is not None else None
            ),
        }


def starts_with_summary_turn(messages: Sequence[BaseMessage]) -> bool:
    """摘要 Turn 固定在历史第一位；用首条消息判断它是否还在最终请求里。"""
    return (
        bool(messages)
        and isinstance(messages[0], HumanMessage)
        and messages[0].content == SUMMARY_HISTORY_MARKER
    )


def final_summary_usage(
    summary_planned: bool,
    records: Sequence[ModelRequestBudget],
) -> tuple[bool, bool]:
    """返回 (summary_used, summary_trimmed)，复用现有 ModelRequest 记录。

    - 只看 overflow_reason is None 的记录（真正发起的模型请求）；
    - 取最后一条真正执行的请求；
    - 摘要 Turn 固定在历史第一位，检查首条消息即可。
    """
    if not summary_planned:
        return False, False
    actual = next(
        (record for record in reversed(records) if record.overflow_reason is None),
        None,
    )
    if actual is None:
        return False, False
    used = starts_with_summary_turn(actual.messages)
    return used, not used


class ContextOverflowError(AppError):
    """Guard 阻断模型调用时抛出；具体 HTTP/SSE 映射留给接线阶段。"""

    def __init__(self, reason: ContextOverflowReason) -> None:
        self.reason = reason
        if reason in (
            ContextOverflowReason.INPUT,
            ContextOverflowReason.ACTIVE_TURN,
        ):
            super().__init__(
                message="当前对话上下文超出模型上限，请精简问题或新开会话。",
                code=1422,
                http_status=422,
            )
        else:
            super().__init__(
                message="模型上下文配置不足，请联系管理员。",
                code=500,
                http_status=500,
            )


@dataclass(frozen=True)
class _Turn:
    messages: list[BaseMessage]
    complete: bool


def _is_complete_turn(messages: list[BaseMessage]) -> bool:
    """校验 user 开始、assistant 结束，且所有 tool_call_id 成对。"""
    if not messages or not isinstance(messages[0], HumanMessage):
        return False

    pending: set[str] = set()
    last_index = len(messages) - 1
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            if index != 0:
                return False
            continue

        if isinstance(message, AIMessage):
            if pending:
                return False
            calls = message.tool_calls or []
            ids = [
                call.get("id")
                for call in calls
                if isinstance(call, dict)
            ]
            if (
                len(ids) != len(calls)
                or not all(isinstance(call_id, str) and call_id for call_id in ids)
                or len(set(ids)) != len(ids)
            ):
                return False
            pending.update(ids)
            if not calls and index != last_index:
                return False
            continue

        if isinstance(message, ToolMessage):
            call_id = message.tool_call_id
            if not call_id or call_id not in pending:
                return False
            pending.remove(call_id)
            continue

        return False

    return (
        not pending
        and isinstance(messages[-1], AIMessage)
        and not messages[-1].tool_calls
    )


def _group_turns(messages: list[BaseMessage]) -> list[_Turn]:
    """按 HumanMessage 分组；首个 Human 之前的孤立消息标记为不完整。"""
    turns: list[_Turn] = []
    current: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            if current:
                turns.append(_Turn(current, _is_complete_turn(current)))
            current = [message]
        elif current:
            current.append(message)
        else:
            turns.append(_Turn([message], False))
    if current:
        turns.append(_Turn(current, _is_complete_turn(current)))
    return turns


def _request_total(
    *,
    system_text: str,
    messages: list[BaseMessage],
    tools: list[Any],
    counter: TokenCounter,
) -> tuple[int, int, int, int, int]:
    system_tokens = counter.count_text(system_text) + (
        MESSAGE_OVERHEAD_TOKENS if system_text else 0
    )
    message_tokens = counter.count_messages(messages)
    tool_schema_tokens = counter.count_tools(tools)
    protocol_tokens = REQUEST_OVERHEAD_TOKENS
    total = system_tokens + message_tokens + tool_schema_tokens + protocol_tokens
    return total, system_tokens, message_tokens, tool_schema_tokens, protocol_tokens


def _overflow_reason(
    *,
    system_tokens: int,
    tool_schema_tokens: int,
    protocol_tokens: int,
    input_limit: int,
) -> ContextOverflowReason:
    if system_tokens + tool_schema_tokens + protocol_tokens >= input_limit:
        return ContextOverflowReason.SYSTEM
    return ContextOverflowReason.ACTIVE_TURN


def check_model_request(
    request: ModelRequest[Any],
    policy: ContextPolicy,
    *,
    counter: TokenCounter | None = None,
) -> ModelRequestBudget:
    """检查最终 ModelRequest；只裁剪 Run 边界前的完整历史 Turn。"""
    counter = counter or default_token_counter()
    messages = list(request.messages)
    tools = list(request.tools or [])
    system_text = request.system_message.text if request.system_message else ""
    input_limit = (
        policy.context_window - policy.max_output_tokens - policy.reserve_tokens
    )
    total, system_tokens, _message_tokens, tool_schema_tokens, protocol_tokens = (
        _request_total(
            system_text=system_text,
            messages=messages,
            tools=tools,
            counter=counter,
        )
    )

    state = request.state if isinstance(request.state, dict) else {}
    raw_start = state.get("context_run_start")
    run_start = (
        raw_start
        if isinstance(raw_start, int)
        and not isinstance(raw_start, bool)
        and 0 <= raw_start <= len(messages)
        else None
    )
    active_messages = len(messages) - run_start if run_start is not None else 0

    def result(
        *,
        final_messages: list[BaseMessage],
        trimmed_messages: int = 0,
        trimmed_turns: int = 0,
        overflow_reason: ContextOverflowReason | None = None,
        total_tokens: int | None = None,
    ) -> ModelRequestBudget:
        final_message_tokens = counter.count_messages(final_messages)
        estimated = (
            system_tokens
            + final_message_tokens
            + tool_schema_tokens
            + protocol_tokens
            if total_tokens is None
            else total_tokens
        )
        return ModelRequestBudget(
            messages=final_messages,
            system_tokens=system_tokens,
            message_tokens=final_message_tokens,
            tool_schema_tokens=tool_schema_tokens,
            protocol_tokens=protocol_tokens,
            estimated_input_tokens=estimated,
            input_limit_tokens=input_limit,
            over_by_tokens=max(0, estimated - input_limit),
            run_start_index=run_start,
            active_turn_messages=active_messages,
            trimmed_messages=trimmed_messages,
            trimmed_turns=trimmed_turns,
            overflow_reason=overflow_reason,
        )

    if not policy.config_valid or input_limit <= 0:
        return result(
            final_messages=messages,
            overflow_reason=ContextOverflowReason.CONFIG,
        )

    if total <= input_limit:
        return result(final_messages=messages)

    reason = _overflow_reason(
        system_tokens=system_tokens,
        tool_schema_tokens=tool_schema_tokens,
        protocol_tokens=protocol_tokens,
        input_limit=input_limit,
    )
    if not policy.budget_enabled or run_start is None:
        return result(
            final_messages=messages,
            overflow_reason=reason,
        )

    prefix = messages[:run_start]
    active = messages[run_start:]
    turns = _group_turns(prefix)
    trimmed_prefix = list(prefix)
    trimmed_messages = 0
    trimmed_turns = 0
    current_total = total

    for turn in turns:
        if not turn.complete:
            break
        trimmed_prefix = trimmed_prefix[len(turn.messages) :]
        trimmed_messages += len(turn.messages)
        trimmed_turns += 1
        current_total, _, _, _, _ = _request_total(
            system_text=system_text,
            messages=[*trimmed_prefix, *active],
            tools=tools,
            counter=counter,
        )
        if current_total <= input_limit:
            break

    final_messages = [*trimmed_prefix, *active]
    if current_total > input_limit:
        return result(
            final_messages=final_messages,
            trimmed_messages=trimmed_messages,
            trimmed_turns=trimmed_turns,
            overflow_reason=reason,
            total_tokens=current_total,
        )
    return result(
        final_messages=final_messages,
        trimmed_messages=trimmed_messages,
        trimmed_turns=trimmed_turns,
        total_tokens=current_total,
    )


class ContextBudgetMiddleware(AgentMiddleware):
    """在每个 model node 前执行 Guard；不裁剪当前 Run 的消息。"""

    state_schema = ContextBudgetState

    def __init__(
        self,
        policy: ContextPolicy,
        *,
        counter: TokenCounter | None = None,
        records: list[ModelRequestBudget] | None = None,
        history_message_count: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.counter = counter or default_token_counter()
        self.records = records if records is not None else []
        self.history_message_count = history_message_count
        self.request_id = request_id

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.history_message_count is not None:
            return {"context_run_start": self.history_message_count}
        return {"context_run_start": len(state.get("messages") or [])}

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.history_message_count is not None:
            return {"context_run_start": self.history_message_count}
        return {"context_run_start": len(state.get("messages") or [])}

    def _prepare(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        budget = check_model_request(request, self.policy, counter=self.counter)
        self.records.append(budget)
        logger.bind(
            event="ai_context.guard.request",
            request_id=self.request_id,
        ).info(
            "模型请求预算 request_id={} estimated={} limit={} active={} "
            "trimmed_messages={} trimmed_turns={} overflow={}",
            self.request_id,
            budget.estimated_input_tokens,
            budget.input_limit_tokens,
            budget.active_turn_messages,
            budget.trimmed_messages,
            budget.trimmed_turns,
            budget.overflow_reason.value if budget.overflow_reason else None,
        )
        logger.bind(
            event="ai_context.guard.detail",
            request_id=self.request_id,
        ).debug(
            "模型请求明细 system={} messages={} tools={} budget={}",
            request.system_message.content if request.system_message else None,
            [
                {
                    "type": type(message).__name__,
                    "content": message.content,
                    "tool_calls": getattr(message, "tool_calls", None),
                    "tool_call_id": getattr(message, "tool_call_id", None),
                }
                for message in budget.messages
            ],
            [getattr(tool, "name", type(tool).__name__) for tool in request.tools or []],
            budget.as_dict(),
        )
        if budget.overflow_reason is not None:
            logger.bind(
                event="ai_context.guard",
                overflow_reason=budget.overflow_reason.value,
                estimated_input_tokens=budget.estimated_input_tokens,
                input_limit_tokens=budget.input_limit_tokens,
                active_turn_messages=budget.active_turn_messages,
                trimmed_messages=budget.trimmed_messages,
                trimmed_turns=budget.trimmed_turns,
            ).warning("上下文 Guard 阻止模型调用")
            raise ContextOverflowError(budget.overflow_reason)
        if budget.trimmed_messages:
            logger.bind(
                event="ai_context.guard.trimmed",
                estimated_input_tokens=budget.estimated_input_tokens,
                input_limit_tokens=budget.input_limit_tokens,
                trimmed_messages=budget.trimmed_messages,
                trimmed_turns=budget.trimmed_turns,
            ).info("上下文 Guard 已裁剪历史前缀")
            return request.override(messages=budget.messages)
        return request

    def wrap_model_call(self, request, handler):
        return handler(self._prepare(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._prepare(request))


def guard_messages(
    messages: list[BaseMessage],
    policy: ContextPolicy,
    *,
    tools: list[Any] | None = None,
    counter: TokenCounter | None = None,
    records: list[ModelRequestBudget] | None = None,
) -> ModelRequestBudget:
    """对已经组装完成的最终消息做硬检查（纯 RAG 路径使用）。

    前导 `SystemMessage` 合并为 system 文本单独计数；其余消息按当前 Turn 处理，
    因此超限时不会被裁剪。
    """
    counter = counter or default_token_counter()
    remaining = list(messages)
    system_parts: list[str] = []
    while remaining and isinstance(remaining[0], SystemMessage):
        system_parts.append(remaining.pop(0).text)

    request = ModelRequest(
        model=None,
        messages=remaining,
        system_message=(
            SystemMessage(content="\n\n".join(system_parts)) if system_parts else None
        ),
        tools=list(tools or []),
        state={"context_run_start": 0},
    )
    budget = check_model_request(request, policy, counter=counter)
    if records is not None:
        records.append(budget)
    return budget
