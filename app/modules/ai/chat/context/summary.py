"""摘要与原始历史的组合（纯函数：不访问数据库、不调用 LLM）。"""

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID


class MessageLike(Protocol):
    """只依赖消息主键，避免 context 层耦合 ORM 模型。"""

    id: UUID


def split_by_cursor[MessageT: MessageLike](
    messages: Sequence[MessageT], cursor_message_id: UUID | None
) -> tuple[list[MessageT], list[MessageT]]:
    """按摘要覆盖游标切分消息，返回 (已覆盖, 未覆盖)。

    前置条件：messages 已按 MessageRepository 的 (create_time, id) 排序。
    本函数不排序，也不比较 UUID 大小，只按序列位置切分。
    """
    items = list(messages)
    if cursor_message_id is None:
        return [], items
    for index, message in enumerate(items):
        if message.id == cursor_message_id:
            return items[: index + 1], items[index + 1 :]
    # 游标不在序列中：全部视为未覆盖，宁可重复摘要也不丢消息
    return [], items
