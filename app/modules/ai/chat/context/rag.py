"""RAG 命中裁剪与渲染（纯函数，不执行检索）。"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.modules.ai.chat.context.estimator import TokenCounter, default_token_counter
from app.modules.ai.chat.context.types import ContextHit
from app.modules.ai.rag.retrieval import build_sources, format_context


@dataclass(frozen=True)
class RagFit:
    """一次 RAG 裁剪结果；hits/context/sources 来自同一份 kept hits。"""

    hits: list[ContextHit]
    context: str
    sources: list[dict[str, Any]]
    tokens: int
    truncated: bool


def _render(hits: Sequence[ContextHit], start: int) -> str:
    return format_context([dict(hit) for hit in hits], start)


def _truncate_single_hit(
    hit: ContextHit,
    max_tokens: int,
    start: int,
    counter: TokenCounter,
) -> ContextHit | None:
    """保留 metadata，只收缩 content；二分找到能放入预算的最长前缀。"""
    content = str(hit.get("content") or "")
    if not content:
        return None

    best: ContextHit | None = None
    low, high = 1, len(content)
    while low <= high:
        mid = (low + high) // 2
        candidate = dict(hit)
        candidate["content"] = content[:mid] + ("…" if mid < len(content) else "")
        if counter.count_text(_render([candidate], start)) <= max_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def fit_hits(
    hits: Sequence[ContextHit],
    *,
    max_tokens: int | None,
    start: int,
    counter: TokenCounter | None = None,
) -> RagFit:
    """按最终格式化 context Token 裁剪命中；`max_tokens=None` 时不裁剪。"""
    counter = counter or default_token_counter()
    source = list(hits or [])
    if max_tokens is not None and max_tokens <= 0:
        return RagFit(hits=[], context="", sources=[], tokens=0, truncated=bool(source))

    if max_tokens is None:
        kept: list[ContextHit] = [dict(hit) for hit in source]
        content_truncated = False
    else:
        kept = []
        content_truncated = False
        for hit in source:
            candidate: ContextHit = dict(hit)
            if counter.count_text(_render([*kept, candidate], start)) <= max_tokens:
                kept.append(candidate)
                continue
            if not kept:
                truncated_hit = _truncate_single_hit(
                    candidate, max_tokens, start, counter
                )
                if truncated_hit is not None:
                    kept.append(truncated_hit)
                    content_truncated = len(str(truncated_hit.get("content") or "")) < len(
                        str(candidate.get("content") or "")
                    )
            break

        # 最终格式化后再校验一次，吸收估算/分隔符误差。
        while kept and counter.count_text(_render(kept, start)) > max_tokens:
            kept.pop()

    context = _render(kept, start)
    tokens = counter.count_text(context)
    sources = build_sources([dict(hit) for hit in kept], start)
    return RagFit(
        hits=kept,
        context=context,
        sources=sources,
        tokens=tokens,
        truncated=content_truncated or len(kept) < len(source),
    )
