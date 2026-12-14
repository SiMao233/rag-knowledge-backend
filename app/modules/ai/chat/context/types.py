"""上下文预算的纯数据结构。

`ContextHit` 直接复用 RAG 检索返回的 dict 结构（键见
`app/modules/ai/rag/retrieval.py::retrieve_hits`），不做 dataclass 转换；
`format_context` / `build_sources` 都消费同一份 dict。
"""

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Required, TypedDict


class WindowSource(StrEnum):
    """最终上下文窗口的来源。"""

    MODEL = "model"
    DEFAULT = "default"


class ContextOverflowReason(StrEnum):
    """上下文超限原因。"""

    INPUT = "input"
    SYSTEM = "system"
    CONFIG = "config"
    ACTIVE_TURN = "active_turn"


class ContextHit(TypedDict, total=False):
    """一次 RAG 检索命中的稳定字段（仅类型提示，不改变运行时 dict）。"""

    chunk_id: str | None
    document_id: str | None
    document_name: str | None
    file_id: str | None
    knowledge_base_id: str | None
    knowledge_base_name: str | None
    seq_no: int | None
    content: Required[str]
    score: float | None
    retrievers: list[str] | None


@dataclass(frozen=True)
class ContextPolicy:
    """一次请求内不可变的上下文/工具预算。"""

    budget_enabled: bool
    context_window: int
    window_source: WindowSource
    window_reason: str
    max_output_tokens: int
    raw_max_output_tokens: int
    reserve_tokens: int
    tool_schema_reserve_tokens: int
    available_input_tokens: int
    history_turns: int
    rag_max_tokens: int
    max_message_chars: int
    tool_max_calls: int
    tool_result_max_tokens: int
    tool_result_reserve_tokens: int
    max_tool_output_chars: int
    tools_enabled: bool
    config_valid: bool = True
    summary_max_tokens: int = 2560


@dataclass(frozen=True)
class ContextStats:
    """预算结果的可解释拆解（写日志/审计用，不进入模型）。"""

    budget_enabled: bool = True
    context_window: int = 0
    window_source: str = ""
    window_reason: str = ""
    max_output_tokens: int = 0
    raw_max_output_tokens: int = 0
    reserve_tokens: int = 0
    tool_schema_tokens: int = 0
    system_prompt_tokens: int = 0
    user_input_tokens: int = 0
    rag_tokens: int = 0
    history_tokens: int = 0
    protocol_overhead_tokens: int = 0
    tool_call_arg_tokens: int = 0
    tool_result_tokens: int = 0
    estimated_input_tokens: int = 0
    input_limit_tokens: int = 0
    over_by_tokens: int = 0
    history_turns: int = 0
    history_messages: int = 0
    history_dropped_messages: int = 0
    history_truncated_messages: int = 0
    summary_planned: bool = False
    summary_used: bool = False
    summary_trimmed: bool = False
    summary_version: int = 0
    summary_covered_message_count: int = 0
    summary_token_count: int = 0
    raw_history_message_count: int = 0
    raw_history_token_count: int = 0
    summary_fallback_reason: str | None = None
    rag_hits: int = 0
    rag_hits_kept: int = 0
    rag_truncated: bool = False
    tool_result_reserve_tokens: int = 0

    def as_dict(self) -> dict[str, Any]:
        """转为可 JSON 序列化的 dict（StrEnum 统一转字符串）。"""
        return {
            key: str(value) if isinstance(value, StrEnum) else value
            for key, value in asdict(self).items()
        }


@dataclass(frozen=True)
class ContextPlan:
    """一次初始上下文分配的结果。"""

    history: list[tuple[str, str]]
    hits: list[ContextHit]
    context: str
    sources: list[dict[str, Any]]
    stats: ContextStats
    overflow_reason: ContextOverflowReason | None = None

    @property
    def overflow(self) -> bool:
        return self.overflow_reason is not None

    def stats_dict(self) -> dict[str, Any]:
        """审计用统计（不包含历史/命中正文）。"""
        data = self.stats.as_dict()
        data["overflow_reason"] = (
            self.overflow_reason.value if self.overflow_reason is not None else None
        )
        return data
