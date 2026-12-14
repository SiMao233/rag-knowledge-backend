"""初始上下文预算分配（纯函数，不访问数据库、不调用模型）。"""

from collections.abc import Sequence
from typing import Any

from app.modules.ai.chat.context.estimator import (
    MESSAGE_OVERHEAD_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    TokenCounter,
    default_token_counter,
)
from app.modules.ai.chat.context.history import HistoryFit, fit_history
from app.modules.ai.chat.context.rag import RagFit, fit_hits
from app.modules.ai.chat.context.types import (
    ContextHit,
    ContextOverflowReason,
    ContextPlan,
    ContextPolicy,
    ContextStats,
)
from app.modules.ai.summary_context import (
    SummaryContext,
    SummaryFallbackReason,
    build_summary_turn,
)


def _base_system_tokens(system_prompt: str, counter: TokenCounter) -> int:
    text = system_prompt or ""
    return counter.count_text(text) + (MESSAGE_OVERHEAD_TOKENS if text else 0)


def _system_and_rag_tokens(
    *,
    system_prompt: str,
    rag_context: str,
    context_as_message: bool,
    grounding: bool,
    no_evidence_note: bool,
    counter: TokenCounter,
) -> tuple[int, int]:
    """返回 (基础 system tokens, RAG 增量/独立消息 tokens)，不重复计数。"""
    # 延迟导入：避免 chat.messages → chat.runtime → context.types 的包初始化环。
    from app.modules.ai.chat.messages import compose_system_prompt

    base_tokens = _base_system_tokens(system_prompt, counter)
    if context_as_message:
        block = compose_system_prompt(
            "",
            rag_context,
            grounding=grounding,
            no_evidence_note=no_evidence_note,
        )
        rag_tokens = counter.count_text(block) + (
            MESSAGE_OVERHEAD_TOKENS if block else 0
        )
        return base_tokens, rag_tokens

    final_system = compose_system_prompt(
        system_prompt,
        rag_context,
        grounding=grounding,
        no_evidence_note=no_evidence_note,
    )
    final_tokens = counter.count_text(final_system) + (
        MESSAGE_OVERHEAD_TOKENS if final_system else 0
    )
    return base_tokens, max(0, final_tokens - base_tokens)


def _overflow_reason(
    *,
    base_system_tokens: int,
    user_input_tokens: int,
    tool_schema_tokens: int,
    protocol_tokens: int,
    input_limit: int,
) -> ContextOverflowReason:
    if base_system_tokens + tool_schema_tokens + protocol_tokens >= input_limit:
        return ContextOverflowReason.SYSTEM
    if user_input_tokens > 0:
        return ContextOverflowReason.INPUT
    return ContextOverflowReason.CONFIG


def _stats(
    *,
    policy: ContextPolicy,
    base_system_tokens: int,
    user_input_tokens: int,
    rag_tokens: int,
    tool_schema_tokens: int,
    protocol_tokens: int,
    input_limit: int,
    history: HistoryFit,
    rag: RagFit,
    total_rag_hits: int,
    tool_reserve: int,
    summary: SummaryContext | None = None,
    summary_planned: bool = False,
    summary_token_count: int = 0,
    summary_fallback_reason: str | None = None,
) -> ContextStats:
    effective_summary_tokens = summary_token_count if summary_planned else 0
    estimated = (
        base_system_tokens
        + rag_tokens
        + user_input_tokens
        + history.tokens
        + effective_summary_tokens
        + tool_schema_tokens
        + protocol_tokens
    )
    return ContextStats(
        budget_enabled=policy.budget_enabled,
        context_window=policy.context_window,
        window_source=policy.window_source.value,
        window_reason=policy.window_reason,
        max_output_tokens=policy.max_output_tokens,
        raw_max_output_tokens=policy.raw_max_output_tokens,
        reserve_tokens=policy.reserve_tokens,
        tool_schema_tokens=tool_schema_tokens,
        system_prompt_tokens=base_system_tokens,
        user_input_tokens=user_input_tokens,
        rag_tokens=rag_tokens,
        history_tokens=history.tokens,
        protocol_overhead_tokens=protocol_tokens,
        tool_call_arg_tokens=0,
        tool_result_tokens=0,
        estimated_input_tokens=estimated,
        input_limit_tokens=input_limit,
        over_by_tokens=max(0, estimated - input_limit),
        history_turns=history.turns,
        history_messages=history.messages,
        history_dropped_messages=history.dropped_messages,
        history_truncated_messages=history.truncated_messages,
        summary_planned=summary_planned,
        summary_used=False,
        summary_trimmed=False,
        summary_version=summary.version if summary is not None else 0,
        summary_covered_message_count=(
            summary.covered_message_count if summary is not None else 0
        ),
        summary_token_count=effective_summary_tokens,
        raw_history_message_count=history.messages,
        raw_history_token_count=history.tokens,
        summary_fallback_reason=summary_fallback_reason,
        rag_hits=total_rag_hits,
        rag_hits_kept=len(rag.hits),
        rag_truncated=rag.truncated,
        tool_result_reserve_tokens=tool_reserve,
    )


def _fit_history_with_summary(
    *,
    history: Sequence[tuple[str, str]],
    post_summary_history: Sequence[tuple[str, str]] | None,
    summary_block: Sequence[tuple[str, str]],
    summary_tokens: int,
    loader_reason: str | None,
    policy: ContextPolicy,
    max_tokens: int | None,
    newest_post_summary_turn_tokens: int,
    counter: TokenCounter,
) -> tuple[HistoryFit, bool, str | None]:
    """裁剪原始历史；摘要块单独计数，不经过 fit_history。

    摘要放不下时回退完整 `history`，保证覆盖消息不会因加载层只保留
    游标后消息而静默丢失。
    """
    use_summary = bool(summary_block) and policy.history_turns > 0
    reason = loader_reason
    if summary_block and policy.history_turns <= 0:
        reason = SummaryFallbackReason.HISTORY_DISABLED.value
    elif (
        use_summary
        and max_tokens is not None
        and summary_tokens + newest_post_summary_turn_tokens > max_tokens
    ):
        use_summary = False
        reason = SummaryFallbackReason.OVER_BUDGET.value

    raw_source = (post_summary_history or []) if use_summary else history
    raw_budget = (
        max(0, max_tokens - summary_tokens)
        if use_summary and max_tokens is not None
        else max_tokens
    )
    raw = fit_history(
        raw_source,
        max_turns=policy.history_turns,
        max_tokens=raw_budget,
        max_message_chars=policy.max_message_chars,
        counter=counter,
    )
    return raw, use_summary, None if use_summary else reason


def plan_context(
    *,
    policy: ContextPolicy,
    system_prompt: str,
    user_input: str,
    history: Sequence[tuple[str, str]],
    hits: Sequence[ContextHit],
    tools: Sequence[Any] = (),
    context_as_message: bool,
    grounding: bool = False,
    no_evidence_note: bool = False,
    start: int = 0,
    counter: TokenCounter | None = None,
    summary: SummaryContext | None = None,
    post_summary_history: Sequence[tuple[str, str]] | None = None,
    summary_fallback_reason: str | None = None,
) -> ContextPlan:
    """按最终消息结构分配 RAG / 历史预算；不执行检索或模型调用。"""
    counter = counter or default_token_counter()
    source_hits = list(hits or [])
    input_limit = (
        policy.context_window - policy.max_output_tokens - policy.reserve_tokens
    )
    base_system_tokens = _base_system_tokens(system_prompt, counter)
    user_input_tokens = counter.count_text(user_input) + MESSAGE_OVERHEAD_TOKENS
    actual_tool_tokens = counter.count_tools(tools)
    tool_schema_tokens = max(
        actual_tool_tokens,
        policy.tool_schema_reserve_tokens if policy.tools_enabled else 0,
    )
    protocol_tokens = REQUEST_OVERHEAD_TOKENS

    summary_block: list[tuple[str, str]] = []
    summary_tokens = 0
    loader_reason = summary_fallback_reason
    if summary is not None:
        if not summary.content.strip():
            loader_reason = SummaryFallbackReason.EMPTY.value
        else:
            summary_block = build_summary_turn(summary)
            summary_tokens = counter.count_history(summary_block)
            if summary_tokens > policy.summary_max_tokens:
                summary_block, summary_tokens = [], 0
                loader_reason = SummaryFallbackReason.OVER_CAP.value

    if not policy.config_valid or input_limit <= 0:
        empty_history = fit_history(
            [],
            max_turns=0,
            max_tokens=0,
            max_message_chars=policy.max_message_chars,
            counter=counter,
        )
        empty_rag = fit_hits([], max_tokens=0, start=start, counter=counter)
        return ContextPlan(
            history=[],
            hits=[],
            context="",
            sources=[],
            stats=_stats(
                policy=policy,
                base_system_tokens=base_system_tokens,
                user_input_tokens=user_input_tokens,
                rag_tokens=0,
                tool_schema_tokens=tool_schema_tokens,
                protocol_tokens=protocol_tokens,
                input_limit=max(0, input_limit),
                history=empty_history,
                rag=empty_rag,
                total_rag_hits=len(source_hits),
                tool_reserve=0,
                summary=summary,
                summary_fallback_reason=loader_reason,
            ),
            overflow_reason=ContextOverflowReason.CONFIG,
        )

    if not policy.budget_enabled:
        history_fit, summary_planned, summary_reason = _fit_history_with_summary(
            history=history,
            post_summary_history=post_summary_history,
            summary_block=summary_block,
            summary_tokens=summary_tokens,
            loader_reason=loader_reason,
            policy=policy,
            max_tokens=None,
            newest_post_summary_turn_tokens=0,
            counter=counter,
        )
        rag_fit = fit_hits(
            source_hits, max_tokens=None, start=start, counter=counter
        )
        _, rag_tokens = _system_and_rag_tokens(
            system_prompt=system_prompt,
            rag_context=rag_fit.context,
            context_as_message=context_as_message,
            grounding=grounding,
            no_evidence_note=no_evidence_note,
            counter=counter,
        )
        final_history = (
            [*summary_block, *history_fit.history]
            if summary_planned
            else history_fit.history
        )
        return ContextPlan(
            history=final_history,
            hits=rag_fit.hits,
            context=rag_fit.context,
            sources=rag_fit.sources,
            stats=_stats(
                policy=policy,
                base_system_tokens=base_system_tokens,
                user_input_tokens=user_input_tokens,
                rag_tokens=rag_tokens,
                tool_schema_tokens=tool_schema_tokens,
                protocol_tokens=protocol_tokens,
                input_limit=input_limit,
                history=history_fit,
                rag=rag_fit,
                total_rag_hits=len(source_hits),
                tool_reserve=0,
                summary=summary,
                summary_planned=summary_planned,
                summary_token_count=summary_tokens,
                summary_fallback_reason=summary_reason,
            ),
        )

    fixed_tokens = (
        base_system_tokens + user_input_tokens + tool_schema_tokens + protocol_tokens
    )
    dynamic_budget = input_limit - fixed_tokens
    if dynamic_budget < 0:
        empty_history = fit_history(
            [],
            max_turns=0,
            max_tokens=0,
            max_message_chars=policy.max_message_chars,
            counter=counter,
        )
        empty_rag = fit_hits([], max_tokens=0, start=start, counter=counter)
        reason = _overflow_reason(
            base_system_tokens=base_system_tokens,
            user_input_tokens=user_input_tokens,
            tool_schema_tokens=tool_schema_tokens,
            protocol_tokens=protocol_tokens,
            input_limit=input_limit,
        )
        return ContextPlan(
            history=[],
            hits=[],
            context="",
            sources=[],
            stats=_stats(
                policy=policy,
                base_system_tokens=base_system_tokens,
                user_input_tokens=user_input_tokens,
                rag_tokens=0,
                tool_schema_tokens=tool_schema_tokens,
                protocol_tokens=protocol_tokens,
                input_limit=input_limit,
                history=empty_history,
                rag=empty_rag,
                total_rag_hits=len(source_hits),
                tool_reserve=0,
                summary=summary,
                summary_fallback_reason=loader_reason,
            ),
            overflow_reason=reason,
        )

    tool_reserve = 0
    if policy.tools_enabled and dynamic_budget > 0:
        tool_reserve = min(
            policy.tool_result_reserve_tokens, max(1, dynamic_budget // 3)
        )
    available = max(0, dynamic_budget - tool_reserve)

    newest_turn = fit_history(
        history,
        # history_turns=0 表示不保留历史，不能为它预留历史预算。
        max_turns=min(1, policy.history_turns),
        max_tokens=None,
        max_message_chars=policy.max_message_chars,
        counter=counter,
    )
    newest_for_summary = newest_turn
    if summary_block and post_summary_history is not None:
        newest_for_summary = fit_history(
            post_summary_history,
            max_turns=min(1, policy.history_turns),
            max_tokens=None,
            max_message_chars=policy.max_message_chars,
            counter=counter,
        )
    history_floor = (
        min(newest_turn.tokens, available // 2) if newest_turn.history else 0
    )
    rag_allowance = min(
        policy.rag_max_tokens, max(0, available - history_floor)
    )
    rag_budget = rag_allowance
    if context_as_message and rag_budget > 0:
        rag_budget = max(0, rag_budget - MESSAGE_OVERHEAD_TOKENS)

    rag_fit = fit_hits(
        source_hits, max_tokens=rag_budget, start=start, counter=counter
    )
    _, rag_tokens = _system_and_rag_tokens(
        system_prompt=system_prompt,
        rag_context=rag_fit.context,
        context_as_message=context_as_message,
        grounding=grounding,
        no_evidence_note=no_evidence_note,
        counter=counter,
    )
    final_fixed = (
        base_system_tokens
        + rag_tokens
        + user_input_tokens
        + tool_schema_tokens
        + protocol_tokens
    )
    history_budget = input_limit - final_fixed - tool_reserve

    if history_budget < 0:
        # 优先收缩 RAG：历史保底不能被 RAG 挤占。
        rag_fit = fit_hits([], max_tokens=0, start=start, counter=counter)
        _, rag_tokens = _system_and_rag_tokens(
            system_prompt=system_prompt,
            rag_context="",
            context_as_message=context_as_message,
            grounding=grounding,
            no_evidence_note=no_evidence_note,
            counter=counter,
        )
        final_fixed = (
            base_system_tokens
            + rag_tokens
            + user_input_tokens
            + tool_schema_tokens
            + protocol_tokens
        )
        history_budget = input_limit - final_fixed - tool_reserve

    if history_budget < 0:
        reason = _overflow_reason(
            base_system_tokens=base_system_tokens,
            user_input_tokens=user_input_tokens,
            tool_schema_tokens=tool_schema_tokens,
            protocol_tokens=protocol_tokens,
            input_limit=input_limit,
        )
        empty_history = fit_history(
            [],
            max_turns=0,
            max_tokens=0,
            max_message_chars=policy.max_message_chars,
            counter=counter,
        )
        return ContextPlan(
            history=[],
            hits=[],
            context="",
            sources=[],
            stats=_stats(
                policy=policy,
                base_system_tokens=base_system_tokens,
                user_input_tokens=user_input_tokens,
                rag_tokens=rag_tokens,
                tool_schema_tokens=tool_schema_tokens,
                protocol_tokens=protocol_tokens,
                input_limit=input_limit,
                history=empty_history,
                rag=rag_fit,
                total_rag_hits=len(source_hits),
                tool_reserve=tool_reserve,
                summary=summary,
                summary_fallback_reason=loader_reason,
            ),
            overflow_reason=reason,
        )

    history_fit, summary_planned, summary_reason = _fit_history_with_summary(
        history=history,
        post_summary_history=post_summary_history,
        summary_block=summary_block,
        summary_tokens=summary_tokens,
        loader_reason=loader_reason,
        policy=policy,
        max_tokens=max(0, history_budget),
        newest_post_summary_turn_tokens=newest_for_summary.tokens,
        counter=counter,
    )
    final_history = (
        [*summary_block, *history_fit.history]
        if summary_planned
        else history_fit.history
    )
    stats = _stats(
        policy=policy,
        base_system_tokens=base_system_tokens,
        user_input_tokens=user_input_tokens,
        rag_tokens=rag_tokens,
        tool_schema_tokens=tool_schema_tokens,
        protocol_tokens=protocol_tokens,
        input_limit=input_limit,
        history=history_fit,
        rag=rag_fit,
        total_rag_hits=len(source_hits),
        tool_reserve=tool_reserve,
        summary=summary,
        summary_planned=summary_planned,
        summary_token_count=summary_tokens,
        summary_fallback_reason=summary_reason,
    )

    if stats.estimated_input_tokens > input_limit and rag_fit.hits:
        # 最终结构仍超限：先丢 RAG，再重算历史。
        rag_fit = fit_hits([], max_tokens=0, start=start, counter=counter)
        _, rag_tokens = _system_and_rag_tokens(
            system_prompt=system_prompt,
            rag_context="",
            context_as_message=context_as_message,
            grounding=grounding,
            no_evidence_note=no_evidence_note,
            counter=counter,
        )
        final_fixed = (
            base_system_tokens
            + rag_tokens
            + user_input_tokens
            + tool_schema_tokens
            + protocol_tokens
        )
        history_fit, summary_planned, summary_reason = _fit_history_with_summary(
            history=history,
            post_summary_history=post_summary_history,
            summary_block=summary_block,
            summary_tokens=summary_tokens,
            loader_reason=loader_reason,
            policy=policy,
            max_tokens=max(0, input_limit - final_fixed - tool_reserve),
            newest_post_summary_turn_tokens=newest_for_summary.tokens,
            counter=counter,
        )
        final_history = (
            [*summary_block, *history_fit.history]
            if summary_planned
            else history_fit.history
        )
        stats = _stats(
            policy=policy,
            base_system_tokens=base_system_tokens,
            user_input_tokens=user_input_tokens,
            rag_tokens=rag_tokens,
            tool_schema_tokens=tool_schema_tokens,
            protocol_tokens=protocol_tokens,
            input_limit=input_limit,
            history=history_fit,
            rag=rag_fit,
            total_rag_hits=len(source_hits),
            tool_reserve=tool_reserve,
            summary=summary,
            summary_planned=summary_planned,
            summary_token_count=summary_tokens,
            summary_fallback_reason=summary_reason,
        )

    if stats.estimated_input_tokens > input_limit:
        reason = _overflow_reason(
            base_system_tokens=base_system_tokens,
            user_input_tokens=user_input_tokens,
            tool_schema_tokens=tool_schema_tokens,
            protocol_tokens=protocol_tokens,
            input_limit=input_limit,
        )
        return ContextPlan(
            history=[],
            hits=[],
            context="",
            sources=[],
            stats=stats,
            overflow_reason=reason,
        )

    return ContextPlan(
        history=final_history,
        hits=rag_fit.hits,
        context=rag_fit.context,
        sources=rag_fit.sources,
        stats=stats,
    )
