"""Agent contextPolicy 的兼容、校验与序列化。"""

import pytest
from pydantic import ValidationError

from app.modules.agent.management.schema import AgentConfig


def test_legacy_agent_config_omits_context_policy() -> None:
    config = AgentConfig.model_validate(
        {
            "system_prompt": "hello",
            "temperature": 0.3,
            "max_tokens": 1024,
            "tools": [],
            "knowledge_ids": [],
            "memory": {},
        }
    )

    assert config.context_policy is None
    assert "context_policy" not in config.model_dump(mode="json")
    assert "contextPolicy" not in config.model_dump(mode="json", by_alias=True)


def test_context_policy_roundtrip_uses_snake_case_storage() -> None:
    config = AgentConfig.model_validate(
        {
            "systemPrompt": "hello",
            "contextPolicy": {
                "historyTurns": 6,
                "ragMaxTokens": 3000,
                "toolMaxCalls": 4,
                "toolResultMaxTokens": 8000,
            },
        }
    )

    stored = config.model_dump(mode="json")
    assert stored["context_policy"] == {
        "history_turns": 6,
        "rag_max_tokens": 3000,
        "tool_max_calls": 4,
        "tool_result_max_tokens": 8000,
    }
    restored = AgentConfig.model_validate(stored)
    assert restored.context_policy is not None
    assert restored.context_policy.history_turns == 6


def test_partial_context_policy_does_not_output_null_fields() -> None:
    config = AgentConfig.model_validate(
        {"contextPolicy": {"historyTurns": 3}}
    )

    dumped = config.model_dump(mode="json", by_alias=True)
    assert dumped["contextPolicy"] == {"historyTurns": 3}


def test_context_policy_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(
            {"contextPolicy": {"historyTurns": 3, "unknown": 1}}
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("historyTurns", -1),
        ("ragMaxTokens", 0),
        ("toolMaxCalls", 0),
        ("toolResultMaxTokens", -10),
    ],
)
def test_context_policy_rejects_invalid_values(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({"contextPolicy": {field: value}})


def test_zero_history_turns_is_valid() -> None:
    config = AgentConfig.model_validate({"contextPolicy": {"historyTurns": 0}})

    assert config.context_policy is not None
    assert config.context_policy.history_turns == 0
