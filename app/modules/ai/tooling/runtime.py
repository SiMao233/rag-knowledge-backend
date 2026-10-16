"""工具运行时：请求级上下文 + `create_agent` 中间件。

与 `registry.py` 的分工：本模块只管「运行期要用的东西」，不放任何工具元数据。

- `ToolContext`：请求级纯数据（当前用户 / Agent）。由 chat 层通过 `build_tools()` 的**闭包**
  注入工具，与已有的 `config` / `cited` 注入是同一范式 —— 不引入新机制、不依赖
  langchain 的运行时注入 API（`ToolRuntime` 那条路在当前版本另有 schema 生成坑）。
- `build_agent_middleware(config)`：**仅当 Agent 启用了 `business_data_query`** 时才返回中间件，
  未启用的 Agent 拿到空列表 → `create_agent` 行为与改造前逐字一致（零中间件）。

中间件职责（两个，都不改 SSE 协议）：
1. 调用次数上限：只约束 `business_data_query`，RAG 等其它工具不受影响；
2. 工具异常语义：把「预期内的基础设施异常」（超时 / 数据库异常）转成固定文案回给模型，
   让模型能如实告知用户「暂时查不了」而不是把异常抛到 SSE（那会变成一条 error 事件）。
   **固定文案不含原始异常信息**（库名 / 连接串 / SQL 片段绝不外泄）。
"""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.modules.ai.tooling.registry import BUSINESS_DATA_QUERY_TOOL

# 工具异常兜底文案（给模型看，可被模型转述给用户）
TOOL_ERROR_TEXT = (
    "业务数据查询暂时不可用（超时或数据库异常）。"
    "请如实告知用户稍后重试，不要用其它方式估算或推测数字。"
)


@dataclass(frozen=True)
class ToolContext:
    """请求级工具上下文（只放纯数据，不含 ORM 对象与数据库会话）。"""

    user_id: UUID | None = None
    agent_id: UUID | None = None


def _safe_tool_error(exc: Exception, request: Any) -> str | None:
    """预期内的基础设施异常 → 固定文案；其余异常返回 `None`（保持原样上抛，行为不变）。"""
    if isinstance(exc, (TimeoutError, SQLAlchemyError)):
        return TOOL_ERROR_TEXT
    return None


async def _safe_tool_error_async(exc: Exception, request: Any) -> str | None:
    """异步路径的事件处理器（`ainvoke` / `astream` 都走这里）。"""
    return _safe_tool_error(exc, request)


def build_agent_middleware(config: dict | None) -> list[Any]:
    """按 Agent 配置返回中间件列表（未启用数据查询工具时返回空列表）。

    延迟导入 langchain：与 chat 层 `from langchain.agents import create_agent` 同一考虑，
    避免在模块导入期拉起 `langchain.agents`。
    """
    enabled = {name for name in ((config or {}).get("tools") or []) if name}
    if BUSINESS_DATA_QUERY_TOOL not in enabled:
        return []

    from langchain.agents.middleware import ToolCallLimitMiddleware, ToolErrorMiddleware

    settings = get_settings()
    return [
        # run_limit 只统计本工具调用次数；超限后该工具被屏蔽，模型仍可继续作答
        ToolCallLimitMiddleware(
            tool_name=BUSINESS_DATA_QUERY_TOOL,
            run_limit=settings.analytics_max_tool_calls,
            exit_behavior="continue",
        ),
        ToolErrorMiddleware(on_error=_safe_tool_error, aon_error=_safe_tool_error_async),
    ]
