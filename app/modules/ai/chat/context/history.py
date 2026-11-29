"""历史 Turn 识别与裁剪（纯函数，不访问数据库）。"""

from collections.abc import Sequence
from dataclasses import dataclass

from app.modules.ai.chat.context.estimator import TokenCounter, default_token_counter


@dataclass(frozen=True)
class HistoryFit:
    """一次历史裁剪结果。"""

    history: list[tuple[str, str]]
    turns: int
    messages: int
    dropped_messages: int
    truncated_messages: int
    tokens: int


def _truncate_content(content: str, limit: int) -> tuple[str, bool]:
    if limit <= 0:
        return "", bool(content)
    if len(content) <= limit:
        return content, False
    if limit == 1:
        return "…", True
    return content[: limit - 1] + "…", True


def _is_complete_turn(turn: list[tuple[str, str, bool]]) -> bool:
    return bool(turn) and turn[0][0] == "user" and turn[-1][0] == "assistant"


def _prepare_turns(
    history: Sequence[tuple[str, str]], max_message_chars: int
) -> list[list[tuple[str, str, bool]]]:
    """按 role 组装完整 Turn；孤立/未完成 Turn 不保留。"""
    turns: list[list[tuple[str, str, bool]]] = []
    current: list[tuple[str, str, bool]] | None = None

    for raw_role, raw_content in history:
        role = str(raw_role)
        content, truncated = _truncate_content(
            str(raw_content or ""), max_message_chars
        )
        item = (role, content, truncated)
        if role == "user":
            if current is not None and _is_complete_turn(current):
                turns.append(current)
            current = [item]
        elif current is not None:
            current.append(item)
        # 孤立 assistant/tool：没有前置 user，直接丢弃

    if current is not None and _is_complete_turn(current):
        turns.append(current)
    return turns


def fit_history(
    history: Sequence[tuple[str, str]],
    *,
    max_turns: int,
    max_tokens: int | None,
    max_message_chars: int,
    counter: TokenCounter | None = None,
) -> HistoryFit:
    """只保留完整 Turn，最多 `max_turns` 轮；`max_tokens=None` 时不做 Token 裁剪。"""
    counter = counter or default_token_counter()
    source = list(history or [])
    complete_turns = _prepare_turns(source, max_message_chars)

    max_turns = max(0, max_turns)
    selected = complete_turns[-max_turns:] if max_turns > 0 else []
    kept_turns: list[list[tuple[str, str, bool]]] = []
    used = 0
    for turn in reversed(selected):
        cost = counter.count_history([(role, content) for role, content, _ in turn])
        if max_tokens is not None and used + cost > max_tokens:
            break
        kept_turns.insert(0, turn)
        used += cost

    flat = [(role, content) for turn in kept_turns for role, content, _ in turn]
    truncated_messages = sum(
        1 for turn in kept_turns for _role, _content, truncated in turn if truncated
    )
    return HistoryFit(
        history=flat,
        turns=len(kept_turns),
        messages=len(flat),
        dropped_messages=len(source) - len(flat),
        truncated_messages=truncated_messages,
        tokens=used,
    )
