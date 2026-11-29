"""Token 估算：保守字符启发式，不引入 tokenizer 依赖。

估算对象以 ChatOpenAI 的 Chat Completions 转换结果为准：
- Human/System/AI 正文计入；
- AI `tool_calls` 的 name/arguments 计入；
- ToolMessage 只计 content/tool_call_id，artifact/metadata/name 不计；
- 工具 schema 用 `convert_to_openai_tool` 序列化后估算。
"""

import json
from collections.abc import Sequence
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

# 每条消息的角色/协议开销；固定请求开销；每个工具 schema 的包装开销。
MESSAGE_OVERHEAD_TOKENS = 4
REQUEST_OVERHEAD_TOKENS = 32
TOOL_OVERHEAD_TOKENS = 16


class TokenCounter(Protocol):
    """可替换的 Token 计数器接口。"""

    def count_text(self, text: str) -> int: ...

    def count_message(self, message: BaseMessage) -> int: ...

    def count_messages(self, messages: Sequence[BaseMessage]) -> int: ...

    def count_history(self, history: Sequence[tuple[str, str]]) -> int: ...

    def count_tools(self, tools: Sequence[Any]) -> int: ...

    def count_request(
        self,
        *,
        system_text: str,
        messages: Sequence[BaseMessage],
        tools: Sequence[Any],
    ) -> int: ...


class HeuristicTokenCounter:
    """字符启发式计数器：非 ASCII 约 1 token，ASCII 约 4 字符 1 token。"""

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        non_ascii = sum(1 for char in text if ord(char) > 127)
        ascii_count = len(text) - non_ascii
        return non_ascii + (ascii_count + 3) // 4

    def _count_json(self, value: Any) -> int:
        if value is None:
            return 0
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            text = str(value)
        return self.count_text(text)

    def _count_content(self, content: Any) -> int:
        if content is None:
            return 0
        if isinstance(content, str):
            return self.count_text(content)
        if isinstance(content, list):
            total = 0
            for block in content:
                if isinstance(block, str):
                    total += self.count_text(block)
                elif isinstance(block, dict) and block.get("type") in (None, "text"):
                    total += self.count_text(str(block.get("text", "")))
                else:
                    # 当前对话是纯文本；非文本块按 JSON 体积保守计入。
                    total += self._count_json(block)
            return total
        return self.count_text(str(content))

    def count_message(self, message: BaseMessage) -> int:
        total = MESSAGE_OVERHEAD_TOKENS + self._count_content(message.content)

        if isinstance(message, ToolMessage):
            # ChatOpenAI 转换后只保留 content/role/tool_call_id。
            return total + self.count_text(str(message.tool_call_id or ""))

        if name := getattr(message, "name", None):
            total += self.count_text(str(name))

        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if not isinstance(call, dict):
                    continue
                total += self.count_text(str(call.get("name") or ""))
                total += self._count_json(call.get("args"))
            for call in message.invalid_tool_calls or []:
                if isinstance(call, dict):
                    total += self.count_text(str(call.get("name") or ""))
                    total += self._count_json(call.get("args"))
            if not message.tool_calls:
                for key in ("tool_calls", "function_call"):
                    if key in message.additional_kwargs:
                        total += self._count_json(message.additional_kwargs[key])
            # reasoning_content 当前不会被 ChatOpenAI 回传，刻意不计。
        return total

    def count_messages(self, messages: Sequence[BaseMessage]) -> int:
        return sum(self.count_message(message) for message in messages)

    def count_history(self, history: Sequence[tuple[str, str]]) -> int:
        return sum(
            MESSAGE_OVERHEAD_TOKENS + self.count_text(content)
            for _role, content in history
        )

    def count_tools(self, tools: Sequence[Any]) -> int:
        total = 0
        for item in tools:
            try:
                payload = item if isinstance(item, dict) else convert_to_openai_tool(item)
            except Exception:  # noqa: BLE001 - 估算失败时退化为字符串体积，不能影响对话
                payload = {"name": getattr(item, "name", "tool"), "description": str(item)}
            total += TOOL_OVERHEAD_TOKENS + self._count_json(payload)
        return total

    def count_request(
        self,
        *,
        system_text: str,
        messages: Sequence[BaseMessage],
        tools: Sequence[Any],
    ) -> int:
        return (
            REQUEST_OVERHEAD_TOKENS
            + self.count_text(system_text)
            + self.count_messages(messages)
            + self.count_tools(tools)
        )


_DEFAULT_COUNTER = HeuristicTokenCounter()


def default_token_counter() -> TokenCounter:
    """返回无状态默认计数器。"""
    return _DEFAULT_COUNTER
