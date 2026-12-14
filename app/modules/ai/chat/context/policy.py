"""上下文策略解析：模型窗口 + Agent 覆盖 + 系统安全上限。"""

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from loguru import logger

from app.core.config import Settings, get_settings
from app.modules.ai.chat.context.types import ContextPolicy, WindowSource

DEFAULT_AGENT_MAX_OUTPUT_TOKENS = 2048
_AGENT_POLICY_KEYS = {
    "history_turns",
    "rag_max_tokens",
    "tool_max_calls",
    "tool_result_max_tokens",
}


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _agent_value(
    raw: Mapping[str, Any] | None,
    key: str,
    *,
    allow_zero: bool,
    agent_id: UUID | None,
) -> int | None:
    if raw is None:
        return None
    value = raw.get(key)
    if value is None:
        return None
    parsed = _non_negative_int(value) if allow_zero else _positive_int(value)
    if parsed is None:
        logger.bind(
            event="ai_context.policy.invalid_agent_value",
            agent_id=agent_id,
            field=key,
            value=repr(value),
        ).warning("忽略非法的 Agent 上下文策略字段 field={}", key)
    return parsed


def resolve_context_policy(
    *,
    config: Mapping[str, Any] | None,
    model_context_window: int | None,
    raw_max_output_tokens: int | None,
    tools_enabled: bool,
    settings: Settings | None = None,
    agent_id: UUID | None = None,
    model_code: str | None = None,
) -> ContextPolicy:
    """解析最终不可变策略；Agent 只能降低，不能突破系统上限。"""
    settings = settings or get_settings()
    clamped: list[str] = []

    model_window = _positive_int(model_context_window)
    mode = settings.ai_context_model_window_source
    if mode == "default":
        context_window = settings.ai_context_default_window
        window_source = WindowSource.DEFAULT
        window_reason = "forced_default"
    elif mode == "model":
        if model_window is None:
            context_window = settings.ai_context_default_window
            window_source = WindowSource.DEFAULT
            window_reason = "model_missing"
        else:
            context_window = model_window
            window_source = WindowSource.MODEL
            window_reason = "forced_model"
    elif model_window is None:
        context_window = settings.ai_context_default_window
        window_source = WindowSource.DEFAULT
        window_reason = "model_missing"
    elif model_window < settings.ai_context_min_model_window:
        context_window = settings.ai_context_default_window
        window_source = WindowSource.DEFAULT
        window_reason = "below_min"
    else:
        context_window = model_window
        window_source = WindowSource.MODEL
        window_reason = "auto_model"

    requested_output = _positive_int(raw_max_output_tokens) or DEFAULT_AGENT_MAX_OUTPUT_TOKENS
    max_output_tokens = min(
        requested_output,
        settings.ai_context_max_output_tokens,
        max(1, context_window // 2),
    )
    if max_output_tokens != requested_output:
        clamped.append("max_output_tokens")

    raw_policy: Mapping[str, Any] | None = None
    if isinstance(config, Mapping):
        candidate = config.get("context_policy")
        if isinstance(candidate, Mapping):
            raw_policy = candidate
            unknown = set(candidate) - _AGENT_POLICY_KEYS
            if unknown:
                logger.bind(
                    event="ai_context.policy.unknown_agent_keys",
                    agent_id=agent_id,
                    keys=sorted(unknown),
                ).warning("忽略未知的 Agent 上下文策略字段 keys={}", sorted(unknown))
        elif candidate is not None:
            logger.bind(
                event="ai_context.policy.invalid_agent_policy",
                agent_id=agent_id,
            ).warning("Agent context_policy 不是对象，按系统默认处理")

    agent_history = _agent_value(
        raw_policy, "history_turns", allow_zero=True, agent_id=agent_id
    )
    agent_rag = _agent_value(
        raw_policy, "rag_max_tokens", allow_zero=False, agent_id=agent_id
    )
    agent_tool_calls = _agent_value(
        raw_policy, "tool_max_calls", allow_zero=False, agent_id=agent_id
    )
    agent_tool_tokens = _agent_value(
        raw_policy, "tool_result_max_tokens", allow_zero=False, agent_id=agent_id
    )

    history_turns = agent_history if agent_history is not None else settings.ai_max_history_rounds
    history_turns = max(0, min(history_turns, settings.ai_max_history_rounds))
    rag_max_tokens = agent_rag if agent_rag is not None else settings.ai_context_rag_max_tokens
    rag_max_tokens = max(1, min(rag_max_tokens, settings.ai_context_rag_max_tokens))
    tool_max_calls = (
        agent_tool_calls if agent_tool_calls is not None else settings.ai_context_max_tool_calls
    )
    tool_max_calls = max(1, min(tool_max_calls, settings.ai_context_max_tool_calls))
    tool_result_max_tokens = (
        agent_tool_tokens
        if agent_tool_tokens is not None
        else settings.ai_context_tool_result_max_tokens
    )
    tool_result_max_tokens = max(
        1, min(tool_result_max_tokens, settings.ai_context_tool_result_max_tokens)
    )

    for name, requested, cap in (
        ("history_turns", agent_history, settings.ai_max_history_rounds),
        ("rag_max_tokens", agent_rag, settings.ai_context_rag_max_tokens),
        ("tool_max_calls", agent_tool_calls, settings.ai_context_max_tool_calls),
        (
            "tool_result_max_tokens",
            agent_tool_tokens,
            settings.ai_context_tool_result_max_tokens,
        ),
    ):
        if requested is not None and requested > cap:
            clamped.append(name)

    tool_schema_reserve_tokens = (
        settings.ai_context_tool_schema_tokens if tools_enabled else 0
    )
    available_raw = (
        context_window
        - max_output_tokens
        - settings.ai_context_reserve_tokens
        - tool_schema_reserve_tokens
    )
    config_valid = available_raw > 0
    available_input_tokens = max(0, available_raw)
    tool_result_reserve_tokens = 0
    if tools_enabled and available_input_tokens > 0:
        tool_result_reserve_tokens = min(
            tool_result_max_tokens,
            max(1, available_input_tokens // 3),
        )
        if tool_result_reserve_tokens != tool_result_max_tokens:
            clamped.append("tool_result_reserve_tokens")

    policy = ContextPolicy(
        budget_enabled=settings.ai_context_budget_enabled,
        context_window=context_window,
        window_source=window_source,
        window_reason=window_reason,
        max_output_tokens=max_output_tokens,
        raw_max_output_tokens=requested_output,
        reserve_tokens=settings.ai_context_reserve_tokens,
        tool_schema_reserve_tokens=tool_schema_reserve_tokens,
        available_input_tokens=available_input_tokens,
        history_turns=history_turns,
        rag_max_tokens=rag_max_tokens,
        max_message_chars=settings.ai_context_max_message_chars,
        tool_max_calls=tool_max_calls,
        tool_result_max_tokens=tool_result_max_tokens,
        tool_result_reserve_tokens=tool_result_reserve_tokens,
        max_tool_output_chars=settings.ai_context_max_tool_output_chars,
        tools_enabled=tools_enabled,
        config_valid=config_valid,
        summary_max_tokens=settings.ai_context_summary_max_tokens,
    )

    log = logger.bind(
        event="ai_context.policy.resolved",
        agent_id=agent_id,
        model_code=model_code,
        context_window=context_window,
        window_source=window_source.value,
        window_reason=window_reason,
        requested_output_tokens=requested_output,
        max_output_tokens=max_output_tokens,
        available_input_tokens=available_input_tokens,
        history_turns=history_turns,
        rag_max_tokens=rag_max_tokens,
        tool_max_calls=tool_max_calls,
        tool_result_max_tokens=tool_result_max_tokens,
        tool_result_reserve_tokens=tool_result_reserve_tokens,
        summary_max_tokens=settings.ai_context_summary_max_tokens,
        config_valid=config_valid,
        clamped=sorted(set(clamped)),
    )
    if not config_valid:
        log.error("上下文窗口不足以容纳输出与安全余量，对话将被阻断")
    elif clamped or window_source != WindowSource.MODEL:
        log.info("上下文策略已解析（存在夹紧或默认窗口）")
    else:
        log.debug("上下文策略已解析")
    return policy
