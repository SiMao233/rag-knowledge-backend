"""Policy Resolver 测试：窗口来源、Agent 覆盖与系统上限。"""

import pytest

from app.core.config import get_settings
from app.modules.ai.chat.context import WindowSource, resolve_context_policy


@pytest.fixture
def context_settings():
    settings = get_settings()
    keys = (
        "ai_context_budget_enabled",
        "ai_context_model_window_source",
        "ai_context_min_model_window",
        "ai_context_default_window",
        "ai_context_max_output_tokens",
        "ai_context_reserve_tokens",
        "ai_context_tool_schema_tokens",
        "ai_context_max_tool_output_chars",
        "ai_context_tool_result_max_tokens",
        "ai_context_max_tool_calls",
        "ai_context_rag_max_tokens",
        "ai_context_max_message_chars",
        "ai_context_summary_max_tokens",
        "ai_max_history_rounds",
    )
    saved = {key: getattr(settings, key) for key in keys}
    yield settings
    for key, value in saved.items():
        setattr(settings, key, value)


def test_policy_uses_model_window_and_clamps_agent_overrides(context_settings) -> None:
    policy = resolve_context_policy(
        config={
            "context_policy": {
                "history_turns": 50,
                "rag_max_tokens": 999999,
                "tool_max_calls": 99,
                "tool_result_max_tokens": 999999,
            }
        },
        model_context_window=256000,
        raw_max_output_tokens=100000,
        tools_enabled=True,
        settings=context_settings,
    )

    assert policy.context_window == 256000
    assert policy.window_source is WindowSource.MODEL
    assert policy.max_output_tokens == 8192
    assert policy.raw_max_output_tokens == 100000
    assert policy.history_turns == context_settings.ai_max_history_rounds
    assert policy.rag_max_tokens == context_settings.ai_context_rag_max_tokens
    assert policy.tool_max_calls == context_settings.ai_context_max_tool_calls
    assert policy.tool_result_max_tokens == context_settings.ai_context_tool_result_max_tokens
    assert policy.tool_result_reserve_tokens == 12000
    assert policy.config_valid is True


def test_auto_mode_falls_back_below_min_window(context_settings) -> None:
    context_settings.ai_context_min_model_window = 4096
    policy = resolve_context_policy(
        config={},
        model_context_window=2048,
        raw_max_output_tokens=2048,
        tools_enabled=False,
        settings=context_settings,
    )

    assert policy.context_window == context_settings.ai_context_default_window
    assert policy.window_source is WindowSource.DEFAULT
    assert policy.window_reason == "below_min"


def test_forced_default_ignores_model_window(context_settings) -> None:
    context_settings.ai_context_model_window_source = "default"
    policy = resolve_context_policy(
        config={},
        model_context_window=256000,
        raw_max_output_tokens=2048,
        tools_enabled=False,
        settings=context_settings,
    )

    assert policy.context_window == context_settings.ai_context_default_window
    assert policy.window_source is WindowSource.DEFAULT
    assert policy.window_reason == "forced_default"


def test_forced_model_allows_small_window(context_settings) -> None:
    context_settings.ai_context_model_window_source = "model"
    policy = resolve_context_policy(
        config={},
        model_context_window=8192,
        raw_max_output_tokens=2048,
        tools_enabled=False,
        settings=context_settings,
    )

    assert policy.context_window == 8192
    assert policy.window_source is WindowSource.MODEL
    assert policy.max_output_tokens == 2048
    assert policy.available_input_tokens == 8192 - 2048 - 1024
    assert policy.config_valid is True


def test_missing_model_window_falls_back(context_settings) -> None:
    policy = resolve_context_policy(
        config={},
        model_context_window=None,
        raw_max_output_tokens=2048,
        tools_enabled=False,
        settings=context_settings,
    )

    assert policy.context_window == context_settings.ai_context_default_window
    assert policy.window_reason == "model_missing"


def test_agent_values_below_caps_are_used(context_settings) -> None:
    policy = resolve_context_policy(
        config={
            "context_policy": {
                "history_turns": 3,
                "rag_max_tokens": 1000,
                "tool_max_calls": 2,
                "tool_result_max_tokens": 4000,
            }
        },
        model_context_window=256000,
        raw_max_output_tokens=2048,
        tools_enabled=True,
        settings=context_settings,
    )

    assert policy.history_turns == 3
    assert policy.rag_max_tokens == 1000
    assert policy.tool_max_calls == 2
    assert policy.tool_result_max_tokens == 4000
    assert policy.tool_result_reserve_tokens == 4000


def test_invalid_agent_values_are_ignored(context_settings) -> None:
    policy = resolve_context_policy(
        config={
            "context_policy": {
                "history_turns": "bad",
                "rag_max_tokens": 0,
                "tool_max_calls": -1,
                "tool_result_max_tokens": None,
            }
        },
        model_context_window=256000,
        raw_max_output_tokens=2048,
        tools_enabled=True,
        settings=context_settings,
    )

    assert policy.history_turns == context_settings.ai_max_history_rounds
    assert policy.rag_max_tokens == context_settings.ai_context_rag_max_tokens
    assert policy.tool_max_calls == context_settings.ai_context_max_tool_calls
    assert policy.tool_result_max_tokens == context_settings.ai_context_tool_result_max_tokens


def test_zero_history_turns_is_allowed(context_settings) -> None:
    policy = resolve_context_policy(
        config={"context_policy": {"history_turns": 0}},
        model_context_window=256000,
        raw_max_output_tokens=2048,
        tools_enabled=False,
        settings=context_settings,
    )

    assert policy.history_turns == 0


def test_budget_disabled_keeps_tool_limits(context_settings) -> None:
    context_settings.ai_context_budget_enabled = False
    policy = resolve_context_policy(
        config={"context_policy": {"tool_max_calls": 3}},
        model_context_window=256000,
        raw_max_output_tokens=2048,
        tools_enabled=True,
        settings=context_settings,
    )

    assert policy.budget_enabled is False
    assert policy.tool_max_calls == 3
    assert policy.max_tool_output_chars == context_settings.ai_context_max_tool_output_chars


def test_window_too_small_marks_config_invalid(context_settings) -> None:
    context_settings.ai_context_model_window_source = "model"
    policy = resolve_context_policy(
        config={},
        model_context_window=2048,
        raw_max_output_tokens=2048,
        tools_enabled=True,
        settings=context_settings,
    )

    assert policy.config_valid is False
    assert policy.available_input_tokens == 0
    assert policy.tool_result_reserve_tokens == 0


def test_tool_result_reserve_is_clamped_to_one_third(context_settings) -> None:
    policy = resolve_context_policy(
        config={},
        model_context_window=16384,
        raw_max_output_tokens=2048,
        tools_enabled=True,
        settings=context_settings,
    )

    available = 16384 - 2048 - 1024 - 1500
    assert policy.tool_result_reserve_tokens == min(12000, available // 3)


def test_policy_resolves_summary_max_tokens(context_settings) -> None:
    context_settings.ai_context_summary_max_tokens = 1234
    policy = resolve_context_policy(
        config={},
        model_context_window=32768,
        raw_max_output_tokens=2048,
        tools_enabled=False,
        settings=context_settings,
    )

    assert policy.summary_max_tokens == 1234
