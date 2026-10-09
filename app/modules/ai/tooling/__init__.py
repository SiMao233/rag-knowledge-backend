"""AI Tool registry metadata and builtins."""

from app.modules.ai.tooling.registry import (
    KNOWLEDGE_RETRIEVAL_TOOL,
    TOOL_REGISTRY,
    WEB_SEARCH_TOOL,
    ToolSpec,
    tool_capability,
)

__all__ = [
    "KNOWLEDGE_RETRIEVAL_TOOL",
    "WEB_SEARCH_TOOL",
    "TOOL_REGISTRY",
    "ToolSpec",
    "tool_capability",
]
