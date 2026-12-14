"""Conversation Summary 生成器：预算、分批、输出校验与增量合并。

本模块不访问数据库，也不解析 Agent/Provider；5.3 的 Worker 负责加载历史、
解析模型并调用 ``generate_summary``。任何失败都抛出异常，不返回部分结果，
因此调用方不会在失败时推进覆盖游标。
"""

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.common.enums import BaseEnum
from app.core.config import Settings, get_settings
from app.modules.ai.chat.context.estimator import (
    MESSAGE_OVERHEAD_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    TokenCounter,
    default_token_counter,
)
from app.modules.ai.chat.messages import chunk_text
from app.modules.ai.reasoning import ReasoningChatOpenAI
from app.modules.ai.summarization.prompts import (
    REQUIRED_SECTIONS,
    SUMMARY_SYSTEM_PROMPT,
    SummaryMessage,
    SummaryStep,
    Turn,
    build_summary_prompt,
    render_turn,
    serialize_result,
)

__all__ = [
    "SummaryBatch",
    "SummaryBudget",
    "SummaryConfigError",
    "SummaryConfigReason",
    "SummaryInputError",
    "SummaryLlmError",
    "SummaryMessage",
    "SummaryOutputInvalidError",
    "SummaryOversizedTurnError",
    "SummaryResult",
    "SummaryResultTooLargeError",
    "SummaryStep",
    "SummaryUsage",
    "SummaryUsageMeter",
    "Turn",
    "build_summary_llm",
    "generate_summary",
    "plan_summary_batches",
    "resolve_summary_budget",
    "validate_summary",
]


class SummaryError(Exception):
    """摘要生成异常基类。"""


class SummaryBudgetError(SummaryError):
    """预算相关异常基类：不重试，不推进覆盖游标。"""


class SummaryConfigReason(BaseEnum):
    """``SummaryConfigError.reason`` 的固定取值，供 5.3 分流记录与告警。"""

    WINDOW_TOO_SMALL = "window_too_small"
    INVALID_BUDGET = "invalid_budget"
    LLM_NOT_CONFIGURED = "llm_not_configured"


class SummaryConfigError(SummaryBudgetError):
    """配置/窗口/模型不可用；``reason`` 区分具体故障，不能一律当作同一种错误。"""

    def __init__(self, reason: SummaryConfigReason, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason.value}: {detail}" if detail else reason.value)


class SummaryOversizedTurnError(SummaryBudgetError):
    """单个完整 Turn 超过摘要历史预算；不截断、不调用 LLM。"""

    def __init__(self, turn_index: int, tokens: int, limit: int) -> None:
        self.turn_index = turn_index
        self.tokens = tokens
        self.limit = limit
        super().__init__(f"turn {turn_index} needs {tokens} tokens > {limit}")


class SummaryResultTooLargeError(SummaryBudgetError):
    """``result`` 旁路序列化后超过独立 Token/字符上限；不截断。"""

    def __init__(
        self,
        step_name: str,
        characters: int,
        tokens: int,
        max_characters: int,
        max_tokens: int,
    ) -> None:
        self.step_name = step_name
        self.characters = characters
        self.tokens = tokens
        self.max_characters = max_characters
        self.max_tokens = max_tokens
        super().__init__(
            f"result of {step_name} is {characters} chars / {tokens} tokens (limits {max_characters} / {max_tokens})"
        )


class SummaryInputError(SummaryError):
    """Turn 为空或结构非法；属于调用方/数据错误，不重试。"""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class SummaryOutputInvalidError(SummaryError):
    """模型输出为空、超长、带前言或六段结构不合法。"""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class SummaryLlmError(SummaryError):
    """模型调用失败；仅保留批次号与异常类型，不记录对话正文。"""

    def __init__(self, batch_index: int, detail: str = "") -> None:
        self.batch_index = batch_index
        self.detail = detail
        super().__init__(f"batch {batch_index}: {detail}" if detail else f"batch {batch_index}")


@dataclass(frozen=True, slots=True)
class SummaryBudget:
    context_window: int
    input_limit: int
    max_output_tokens: int
    reserve_tokens: int
    fixed_tokens: int
    summary_slot_tokens: int
    history_budget: int
    max_turns: int
    result_max_tokens: int
    result_max_chars: int


@dataclass(frozen=True, slots=True)
class SummaryBatch:
    turns: tuple[Turn, ...]
    tokens: int


@dataclass(frozen=True, slots=True)
class SummaryUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


@dataclass(frozen=True, slots=True)
class SummaryResult:
    summary: str
    summary_token_count: int
    batch_count: int
    usage: SummaryUsage


@dataclass
class SummaryUsageMeter:
    """生成过程中的可变累计器；异常路径下 Worker 仍可读取已消耗的用量。

    - ``record_usage``：按批累计 input/output/total，任一 estimated 则最终 estimated；
      合并后保证 ``total >= input + output``。
    - ``completed_batches``：只在输出校验通过后 +1；校验失败只累计 token。
    """

    usage: SummaryUsage = field(default_factory=SummaryUsage)
    completed_batches: int = 0

    def record_usage(self, usage: SummaryUsage) -> None:
        merged = _merge_usage(self.usage, usage)
        if merged.total_tokens < merged.input_tokens + merged.output_tokens:
            merged = SummaryUsage(
                input_tokens=merged.input_tokens,
                output_tokens=merged.output_tokens,
                total_tokens=merged.input_tokens + merged.output_tokens,
                estimated=merged.estimated,
            )
        self.usage = merged


# ---- 预算解析 ----


def resolve_summary_budget(
    context_window: int | None,
    settings: Settings | None = None,
    counter: TokenCounter | None = None,
) -> SummaryBudget:
    """按模型窗口与独立摘要配置计算预算；装不下时按 reason 抛错。"""
    settings = settings or get_settings()
    counter = counter or default_token_counter()

    window = context_window if context_window and context_window > 0 else settings.ai_context_default_window
    if window <= 0:
        raise SummaryConfigError(SummaryConfigReason.WINDOW_TOO_SMALL, f"window={window}")

    max_output = settings.ai_summary_max_output_tokens
    reserve = settings.ai_summary_reserve_tokens
    available = window - max_output - reserve
    if available <= 0:
        raise SummaryConfigError(
            SummaryConfigReason.WINDOW_TOO_SMALL,
            f"window={window}, max_output={max_output}, reserve={reserve}",
        )

    input_limit = min(settings.ai_summary_max_input_tokens, available)
    if input_limit <= 0:
        raise SummaryConfigError(SummaryConfigReason.INVALID_BUDGET, f"input_limit={input_limit}")

    # 请求固定开销：系统提示词 + 协议开销 + prompt 框架（含首次占位文本）
    fixed_tokens = (
        counter.count_text(SUMMARY_SYSTEM_PROMPT)
        + REQUEST_OVERHEAD_TOKENS
        + counter.count_text(build_summary_prompt(None, ()))
    )
    summary_slot_tokens = max_output
    history_budget = input_limit - fixed_tokens - summary_slot_tokens
    if history_budget <= 0:
        raise SummaryConfigError(
            SummaryConfigReason.INVALID_BUDGET,
            f"history_budget={history_budget}, fixed={fixed_tokens}, "
            f"summary_slot={summary_slot_tokens}, input_limit={input_limit}",
        )

    return SummaryBudget(
        context_window=window,
        input_limit=input_limit,
        max_output_tokens=max_output,
        reserve_tokens=reserve,
        fixed_tokens=fixed_tokens,
        summary_slot_tokens=summary_slot_tokens,
        history_budget=history_budget,
        max_turns=settings.ai_summary_batch_max_turns,
        result_max_tokens=settings.ai_summary_result_max_tokens,
        result_max_chars=settings.ai_summary_result_max_chars,
    )


# ---- 分批 ----


def _validate_turn(turn: Turn) -> None:
    if not isinstance(turn, (tuple, list)) or len(turn) != 2:
        raise SummaryInputError("turn_must_have_two_messages")
    user, assistant = turn
    if not isinstance(user, SummaryMessage) or not isinstance(assistant, SummaryMessage):
        raise SummaryInputError("invalid_message")
    if user.role != "user" or assistant.role != "assistant":
        raise SummaryInputError("invalid_turn_roles")
    if user.steps:
        raise SummaryInputError("user_steps_not_allowed")
    for step in assistant.steps:
        if step.kind not in ("retrieval", "tool"):
            raise SummaryInputError(f"invalid_step_kind:{step.kind}")


def _validate_result_sizes(turn: Turn, budget: SummaryBudget, counter: TokenCounter) -> None:
    assistant = turn[1]
    for step in assistant.steps:
        if step.output or step.result is None:
            continue
        try:
            text = serialize_result(step.result)
        except (TypeError, ValueError) as exc:
            raise SummaryInputError("result_not_serializable") from exc
        characters = len(text)
        tokens = counter.count_text(text)
        if characters > budget.result_max_chars or tokens > budget.result_max_tokens:
            raise SummaryResultTooLargeError(
                step.name,
                characters,
                tokens,
                budget.result_max_chars,
                budget.result_max_tokens,
            )


def _count_turn(turn: Turn, counter: TokenCounter) -> int:
    return counter.count_text(render_turn(turn) + "\n\n") + MESSAGE_OVERHEAD_TOKENS * len(turn)


def plan_summary_batches(
    turns: Sequence[Turn],
    budget: SummaryBudget,
    counter: TokenCounter | None = None,
) -> list[SummaryBatch]:
    """校验 Turn 并对完整 Turn 做贪心装箱；不拆分 Turn。"""
    counter = counter or default_token_counter()
    if (
        budget.history_budget <= 0
        or budget.max_turns <= 0
        or budget.result_max_tokens <= 0
        or budget.result_max_chars <= 0
    ):
        raise SummaryConfigError(
            SummaryConfigReason.INVALID_BUDGET,
            f"history_budget={budget.history_budget}, max_turns={budget.max_turns}, "
            f"result_limits={budget.result_max_tokens}/{budget.result_max_chars}",
        )

    items = list(turns)
    if not items:
        raise SummaryInputError("empty_turns")

    for turn in items:
        _validate_turn(turn)
    for turn in items:
        _validate_result_sizes(turn, budget, counter)

    batches: list[SummaryBatch] = []
    current: list[Turn] = []
    current_tokens = 0
    for turn in items:
        tokens = _count_turn(turn, counter)
        if tokens > budget.history_budget:
            # 超大 Turn 单独成批，生成时按预算截断渲染文本；不因单轮过大卡死游标。
            if current:
                batches.append(SummaryBatch(tuple(current), current_tokens))
                current = []
                current_tokens = 0
            batches.append(SummaryBatch((turn,), budget.history_budget))
            continue
        if current and (current_tokens + tokens > budget.history_budget or len(current) >= budget.max_turns):
            batches.append(SummaryBatch(tuple(current), current_tokens))
            current = []
            current_tokens = 0
        current.append(turn)
        current_tokens += tokens
    if current:
        batches.append(SummaryBatch(tuple(current), current_tokens))
    return batches


# ---- 输出校验 ----


def _strip_fence(raw: str) -> str:
    """剥掉一层外层三反引号代码块（可带语言标签）。"""
    text = raw.strip()
    if not text.startswith("```"):
        return text
    match = re.fullmatch(r"```[^\n]*\n?(.*?)\n?```", text, re.DOTALL)
    return match.group(1).strip() if match else text


def validate_summary(raw: str, *, max_output_tokens: int, counter: TokenCounter) -> str:
    """校验六段结构；只保证格式可解析，不代表内容真实或可信。"""
    content = _strip_fence(raw or "").strip()
    if not content:
        raise SummaryOutputInvalidError("empty")
    if counter.count_text(content) > max_output_tokens:
        raise SummaryOutputInvalidError("too_long")

    lines = content.splitlines()
    first = next((line for line in lines if line.strip()), "")
    if first.strip() != f"## {REQUIRED_SECTIONS[0]}":
        raise SummaryOutputInvalidError("preamble")

    headings = tuple(line[3:].strip() for line in lines if line.startswith("## "))
    if headings != REQUIRED_SECTIONS:
        raise SummaryOutputInvalidError("structure")
    return content


# ---- 模型与生成 ----


def build_summary_llm(
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    default_headers: dict[str, str] | None = None,
    *,
    max_output_tokens: int,
    timeout: float | None = None,
) -> ReasoningChatOpenAI:
    """构造摘要专用客户端：温度 0、禁用 SDK 重试、预算与超时独立。"""
    if not (model or "").strip():
        raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "model is empty")
    settings = get_settings()
    return ReasoningChatOpenAI(
        model=model,
        api_key=api_key or "not-set",
        base_url=base_url,
        default_headers=default_headers,
        temperature=0.0,
        max_tokens=max_output_tokens,
        max_retries=0,
        timeout=timeout if timeout is not None else settings.ai_request_timeout,
    )


def _as_non_negative_int(value: Any) -> int | None:
    # type(value) is int 同时拒绝 bool（bool 是 int 的子类）
    if type(value) is not int or value < 0:
        return None
    return value


def _read_usage(response: Any, prompt: str, content: str, counter: TokenCounter) -> SummaryUsage:
    meta = getattr(response, "usage_metadata", None)
    raw = meta if isinstance(meta, dict) else {}
    input_tokens = _as_non_negative_int(raw.get("input_tokens"))
    output_tokens = _as_non_negative_int(raw.get("output_tokens"))
    total_tokens = _as_non_negative_int(raw.get("total_tokens"))

    # total 不得小于 input+output；不一致时整体作废，三字段全部重新估算
    if (
        total_tokens is not None
        and input_tokens is not None
        and output_tokens is not None
        and total_tokens < input_tokens + output_tokens
    ):
        input_tokens = None
        output_tokens = None
        total_tokens = None

    estimated = False
    if input_tokens is None:
        input_tokens = counter.count_request(
            system_text=SUMMARY_SYSTEM_PROMPT,
            messages=[HumanMessage(content=prompt)],
            tools=(),
        )
        estimated = True
    if output_tokens is None:
        output_tokens = counter.count_text(content)
        estimated = True
    if total_tokens is None:
        total_tokens = input_tokens + output_tokens
        estimated = True

    # 缺失字段单独估算后仍可能破坏不变量（如 total 小于估算后的 input+output）
    if total_tokens < input_tokens + output_tokens:
        total_tokens = input_tokens + output_tokens
        estimated = True

    return SummaryUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated=estimated,
    )


def _merge_usage(left: SummaryUsage, right: SummaryUsage) -> SummaryUsage:
    return SummaryUsage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
        estimated=left.estimated or right.estimated,
    )


_TRUNCATED_MARKER = "\n…（内容过长，已截断）"


def _render_turns_with_budget(
    turns: Sequence[Turn], *, max_tokens: int, counter: TokenCounter
) -> str:
    """渲染一批 Turn；超出预算时保留可放入的前缀并标注截断。"""
    rendered = "\n\n".join(render_turn(turn) for turn in turns)
    original_tokens = counter.count_text(rendered)
    if original_tokens <= max_tokens:
        return rendered

    marker_tokens = counter.count_text(_TRUNCATED_MARKER)
    if marker_tokens > max_tokens:
        # 连截断标记都放不下：保留可分类错误，交由 Worker 记录。
        raise SummaryOversizedTurnError(0, original_tokens, max_tokens)

    lo, hi = 0, len(rendered)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter.count_text(rendered[:mid] + _TRUNCATED_MARKER) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    kept_tokens = counter.count_text(rendered[:lo] + _TRUNCATED_MARKER)
    logger.bind(
        event="ai_summary.turn_truncated",
        original_tokens=original_tokens,
        kept_tokens=kept_tokens,
    ).warning(
        "摘要输入超出预算，已截断 original_tokens={} kept_tokens={}",
        original_tokens,
        kept_tokens,
    )
    return rendered[:lo] + _TRUNCATED_MARKER


def _fit_pending_users(
    pending_users: Sequence[SummaryMessage],
    *,
    summary: str,
    batch: SummaryBatch,
    rendered_turns: str,
    budget: SummaryBudget,
    counter: TokenCounter,
) -> str:
    """把 pending 段截断到 prompt 剩余预算；连标记都放不下时整段省略。

    pending 只是「未完成请求」的待办线索，不进入覆盖账本；省略不影响提交游标，
    但能避免单条超长 user 消息让该会话摘要永久 INVALID_BUDGET。
    """
    text = "\n\n".join(f"用户: {message.content}" for message in pending_users)

    def request_tokens(pending: str) -> int:
        prompt = build_summary_prompt(
            summary or None,
            batch.turns,
            rendered_turns=rendered_turns,
            rendered_pending=pending,
        )
        return counter.count_request(
            system_text=SUMMARY_SYSTEM_PROMPT,
            messages=[HumanMessage(content=prompt)],
            tools=(),
        )

    if request_tokens(text) <= budget.input_limit:
        return text

    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if request_tokens(text[:mid] + _TRUNCATED_MARKER) <= budget.input_limit:
            lo = mid
        else:
            hi = mid - 1
    kept = text[:lo] + _TRUNCATED_MARKER
    if request_tokens(kept) > budget.input_limit:
        logger.bind(
            event="ai_summary.pending_dropped",
            pending_count=len(pending_users),
        ).warning(
            "摘要 prompt 剩余预算放不下 pending 段，已省略 pending_count={}",
            len(pending_users),
        )
        return ""
    logger.bind(
        event="ai_summary.pending_truncated",
        pending_count=len(pending_users),
        original_chars=len(text),
        kept_chars=lo,
    ).warning(
        "摘要 pending 段超出预算，已截断 pending_count={} original_chars={} kept_chars={}",
        len(pending_users),
        len(text),
        lo,
    )
    return kept


async def generate_summary(
    llm: Any,
    existing_summary: str | None,
    turns: Sequence[Turn],
    budget: SummaryBudget,
    counter: TokenCounter | None = None,
    *,
    pending_users: Sequence[SummaryMessage] = (),
    before_batch: Callable[[int], Awaitable[None]] | None = None,
    meter: SummaryUsageMeter | None = None,
) -> SummaryResult:
    """按批次串行生成完整摘要；任一批失败即抛出，不返回部分结果。

    ``pending_users`` 是未完成请求（孤立 user / 被覆盖的旧 user），只追加到
    最后一个批次的 prompt；它们不参与完整 Turn 校验与分批。

    ``before_batch`` 在每批 LLM 调用前执行（Worker 用它续租）；回调抛异常时
    立即中止、不返回部分结果。回调位于 LLM 异常包装之外，异常类型不会被改写。

    ``meter`` 是调用方持有的可变累计器：即使中途抛异常，已成功调用的 Usage
    仍可在异常后读取（用于部分批次计费），但不改变“任一批失败整体失败”的语义。
    """
    counter = counter or default_token_counter()
    if llm is None:
        raise SummaryConfigError(SummaryConfigReason.LLM_NOT_CONFIGURED, "llm is None")

    batches = plan_summary_batches(turns, budget, counter)
    summary = (existing_summary or "").strip()
    meter = meter or SummaryUsageMeter()

    for index, batch in enumerate(batches):
        if before_batch is not None:
            await before_batch(index)
        batch_pending = pending_users if index == len(batches) - 1 else ()
        rendered_turns = _render_turns_with_budget(
            batch.turns, max_tokens=budget.history_budget, counter=counter
        )
        rendered_pending = (
            _fit_pending_users(
                batch_pending,
                summary=summary,
                batch=batch,
                rendered_turns=rendered_turns,
                budget=budget,
                counter=counter,
            )
            if batch_pending
            else None
        )
        prompt = build_summary_prompt(
            summary or None,
            batch.turns,
            batch_pending,
            rendered_turns=rendered_turns,
            rendered_pending=rendered_pending,
        )
        request_tokens = counter.count_request(
            system_text=SUMMARY_SYSTEM_PROMPT,
            messages=[HumanMessage(content=prompt)],
            tools=(),
        )
        if request_tokens > budget.input_limit:
            raise SummaryConfigError(
                SummaryConfigReason.INVALID_BUDGET,
                f"batch={index} request_tokens={request_tokens} > input_limit={budget.input_limit}",
            )

        messages = [
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
        try:
            response = await llm.ainvoke(messages)
        except Exception as exc:  # noqa: BLE001 - 统一包装为可分类的摘要异常
            raise SummaryLlmError(index, type(exc).__name__) from exc

        raw = chunk_text(response)
        try:
            summary = validate_summary(
                raw,
                max_output_tokens=budget.max_output_tokens,
                counter=counter,
            )
        except SummaryOutputInvalidError:
            # 该批调用已实际消耗 token：先记账再抛，避免部分批次用量丢失。
            # 记账失败不得覆盖原始输出错误。
            try:
                meter.record_usage(_read_usage(response, prompt, raw, counter))
            except Exception:  # noqa: BLE001 - 旁路记账，失败只记日志
                logger.bind(
                    event="ai_summary.usage_meter_failed", batch_index=index
                ).exception("摘要批次用量记账失败 batch={}", index)
            raise
        meter.record_usage(_read_usage(response, prompt, summary, counter))
        meter.completed_batches += 1

    return SummaryResult(
        summary=summary,
        summary_token_count=counter.count_text(summary),
        batch_count=len(batches),
        usage=meter.usage,
    )
