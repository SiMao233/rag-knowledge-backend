"""历史完整 Turn 识别与裁剪测试。"""

from app.modules.ai.chat.context.history import fit_history


def _fit(history, **kwargs):
    params = {
        "max_turns": 10,
        "max_tokens": None,
        "max_message_chars": 2000,
    }
    params.update(kwargs)
    return fit_history(history, **params)


def test_complete_turn_is_kept() -> None:
    result = _fit([("user", "q"), ("assistant", "a")])

    assert result.history == [("user", "q"), ("assistant", "a")]
    assert result.turns == 1
    assert result.messages == 2
    assert result.dropped_messages == 0


def test_tool_chain_is_kept_as_one_turn_when_complete() -> None:
    result = _fit(
        [("user", "q"), ("assistant", "call"), ("tool", "result"), ("assistant", "final")]
    )

    assert result.turns == 1
    assert result.messages == 4
    assert result.dropped_messages == 0


def test_unfinished_tool_chain_is_dropped_as_a_whole() -> None:
    result = _fit(
        [("user", "q"), ("assistant", "call"), ("tool", "result")]
    )

    assert result.history == []
    assert result.turns == 0
    assert result.dropped_messages == 3


def test_isolated_assistant_and_tool_are_dropped() -> None:
    result = _fit([("assistant", "orphan"), ("tool", "orphan")])

    assert result.history == []
    assert result.dropped_messages == 2


def test_consecutive_users_split_turns_and_user_only_is_dropped() -> None:
    result = _fit(
        [("user", "q1"), ("user", "q2"), ("assistant", "a2")]
    )

    assert result.history == [("user", "q2"), ("assistant", "a2")]
    assert result.turns == 1
    assert result.dropped_messages == 1


def test_max_turns_counts_complete_turns_only() -> None:
    result = _fit(
        [
            ("user", "q1"),
            ("assistant", "a1"),
            ("user", "q2"),
            ("assistant", "a2"),
        ],
        max_turns=1,
    )

    assert result.history == [("user", "q2"), ("assistant", "a2")]
    assert result.turns == 1
    assert result.dropped_messages == 2


def test_max_tokens_none_still_applies_turn_and_char_limits() -> None:
    result = _fit(
        [("user", "q"), ("assistant", "a" * 100)],
        max_turns=0,
        max_tokens=None,
        max_message_chars=10,
    )

    assert result.history == []
    assert result.dropped_messages == 2


def test_message_truncation_counted() -> None:
    result = _fit(
        [("user", "q"), ("assistant", "a" * 100)],
        max_message_chars=10,
    )

    assert result.messages == 2
    assert result.truncated_messages == 1
    assert len(result.history[-1][1]) == 10
    assert result.history[-1][1].endswith("…")


def test_token_budget_stops_on_whole_turn_boundary() -> None:
    history = [
        ("user", "u" * 100),
        ("assistant", "a" * 100),
        ("user", "q" * 20),
        ("assistant", "b" * 20),
    ]
    result = _fit(history, max_tokens=30)

    assert result.history == [("user", "q" * 20), ("assistant", "b" * 20)]
    assert result.turns == 1
