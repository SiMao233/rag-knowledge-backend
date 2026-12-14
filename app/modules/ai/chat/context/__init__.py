"""AI 对话上下文预算基础能力。

本包只处理“已加载的模型窗口、历史、检索命中”如何纳入预算；
不访问数据库、不执行 RAG 检索、不执行工具。
"""

from app.modules.ai.chat.context.budget import plan_context
from app.modules.ai.chat.context.estimator import (
    HeuristicTokenCounter,
    TokenCounter,
    default_token_counter,
)
from app.modules.ai.chat.context.guard import (
    ContextBudgetMiddleware,
    ContextOverflowError,
    ModelRequestBudget,
    check_model_request,
    final_summary_usage,
    guard_messages,
    starts_with_summary_turn,
)
from app.modules.ai.chat.context.history import HistoryFit, fit_history
from app.modules.ai.chat.context.policy import resolve_context_policy
from app.modules.ai.chat.context.rag import RagFit, fit_hits
from app.modules.ai.chat.context.types import (
    ContextHit,
    ContextOverflowReason,
    ContextPlan,
    ContextPolicy,
    ContextStats,
    WindowSource,
)

__all__ = [
    "ContextHit",
    "ContextBudgetMiddleware",
    "ContextOverflowError",
    "ContextOverflowReason",
    "ContextPlan",
    "ContextPolicy",
    "ContextStats",
    "HeuristicTokenCounter",
    "HistoryFit",
    "ModelRequestBudget",
    "RagFit",
    "TokenCounter",
    "WindowSource",
    "default_token_counter",
    "check_model_request",
    "final_summary_usage",
    "fit_history",
    "fit_hits",
    "guard_messages",
    "plan_context",
    "resolve_context_policy",
    "starts_with_summary_turn",
]
