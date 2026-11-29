"""审计内容策略：敏感信息脱敏、长度限制与大小裁剪。

原则：
- 先脱敏、后截断；脱敏不是绝对安全保证，截断也不等于脱敏；
- stdout 日志永不使用本模块的正文，只写长度/哈希等指标；
- 所有裁剪都是确定性的，便于测试与复现。
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import orjson

from app.core.config import get_settings
from app.modules.ai.rag.grounding import EvidenceAssessment

_TRUNCATED_MARK = "…[TRUNCATED]"

# 常见凭证形态：下划线/驼峰键、带空格引号值、Bearer、OpenAI 风格 sk-、AWS Access Key
_SECRET_KEY = (
    r"api[_-]?key|apiKey|access[_-]?key(?:[_-]?id)?|accessKeyId|"
    r"accessToken|refreshToken|secret(?:Key)?|clientSecret|privateKey|"
    r"token|password|passwd|authorization"
)
_SECRET_QUOTED = re.compile(
    rf"(?i)['\"]?({_SECRET_KEY})['\"]?\s*[:=]\s*(['\"])(.*?)\2"
)
_SECRET_BARE = re.compile(
    rf"(?i)['\"]?({_SECRET_KEY})['\"]?\s*[:=]\s*([^\s'\",;]+)"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+")
_SK_KEY = re.compile(r"\bsk-[A-Za-z0-9]{10,}\b")
_AWS_KEY = re.compile(r"\bAKIA[0-9A-Z]{16}\b")


def redact_secrets(text: str) -> tuple[str, bool]:
    """把常见凭证替换为 [REDACTED]；返回 (清洗后文本, 是否命中)。"""
    original = text
    # 先处理 Bearer：否则 Authorization: Bearer xxx 里的 token 会被赋值规则漏掉
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _SECRET_QUOTED.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
    text = _SECRET_BARE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
    text = _SK_KEY.sub("[REDACTED]", text)
    text = _AWS_KEY.sub("[REDACTED]", text)
    return text, text != original


def _limit(mode: str, value: int) -> int:
    """full 模式放宽到 4 倍；summary/off 使用配置值。"""
    return value * 4 if mode == "full" else value


def text_limit(mode: str) -> int:
    """当前内容模式下单个文本字段的字符上限。"""
    return _limit(mode, get_settings().ai_audit_max_text_chars)


def sanitize_text(value: str | None, *, mode: str, limit: int) -> tuple[str | None, bool]:
    """按模式脱敏并截断文本；返回 (结果, 是否发生脱敏或截断)。"""
    if value is None or mode == "off":
        return None, False
    redacted, hit = redact_secrets(value)
    if len(redacted) > limit:
        # 保证结果总长度不超过 limit（error_msg 等 VARCHAR 列有硬上限）
        keep = max(0, limit - len(_TRUNCATED_MARK))
        redacted = redacted[:keep] + _TRUNCATED_MARK
        hit = True
    return redacted, hit


def _parse_tool_input(value: Any) -> Any:
    """工具参数可能是 JSON 字符串（流式分片拼接）或已解析对象。"""
    if not isinstance(value, str):
        return value
    raw = value.strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return value


def _sanitize_json(value: Any, *, mode: str, limit: int) -> Any:
    """递归脱敏 JSON 中的字符串，并按单字段上限截断。"""
    if mode == "off" or value is None:
        return None
    if isinstance(value, str):
        return sanitize_text(value, mode=mode, limit=limit)[0]
    if isinstance(value, dict):
        return {
            str(key): _sanitize_json(item, mode=mode, limit=limit)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item, mode=mode, limit=limit) for item in value]
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _sanitize_sources(
    sources: list[dict] | None,
    *,
    mode: str,
    raw_hits: list[dict] | None = None,
) -> list[dict] | None:
    """检索来源保留 ID/分数/文档名；片段正文受内容模式限制。"""
    if not sources:
        return None
    settings = get_settings()
    snippet_limit = _limit(mode, settings.ai_audit_max_snippet_chars)
    out: list[dict] = []
    for index, source in enumerate(sources):
        raw_content = (
            raw_hits[index].get("content")
            if raw_hits and index < len(raw_hits)
            else source.get("content")
        )
        content, _ = sanitize_text(
            raw_content, mode=mode, limit=snippet_limit
        )
        out.append(
            {
                "index": source.get("index"),
                "type": source.get("type"),
                "chunk_id": _text_or_none(source.get("chunk_id")),
                "document_id": _text_or_none(source.get("document_id")),
                "document_name": source.get("document_name"),
                "knowledge_base_id": _text_or_none(source.get("knowledge_base_id")),
                "knowledge_base_name": source.get("knowledge_base_name"),
                "seq_no": source.get("seq_no"),
                "score": source.get("score"),
                "file_id": _text_or_none(source.get("file_id")),
                "content": content,
            }
        )
    return out


def _text_or_none(value: Any) -> str | None:
    return None if value is None else str(value)


def build_prompt_snapshot(
    *,
    mode: str,
    system_prompt: str,
    history_messages: int,
    rewrite: Any | None,
    hits: list[dict] | None,
    sources: list[dict] | None,
    assessment: EvidenceAssessment | None,
    grounding: bool,
    no_evidence_note: bool,
    abstained: bool,
    context_stats: dict | None = None,
    guard_stats: list[dict] | None = None,
) -> dict:
    """构造本次执行实际使用的提示词/检索关键节点快照。"""
    settings = get_settings()
    text_limit = _limit(mode, settings.ai_audit_max_text_chars)
    system_text, system_hit = sanitize_text(system_prompt, mode=mode, limit=text_limit)

    rewrite_out = None
    if rewrite is not None:
        rewrite_out = {
            "source": getattr(rewrite, "source", None),
            "elapsed_ms": getattr(rewrite, "elapsed_ms", None),
            "original": sanitize_text(
                getattr(rewrite, "original_query", None), mode=mode, limit=text_limit
            )[0],
            "rewritten": sanitize_text(
                getattr(rewrite, "rewritten_query", None), mode=mode, limit=text_limit
            )[0],
        }

    retrieval_out = None
    if hits or assessment is not None:
        retrieval_out = {
            "hit_count": len(hits or []),
            "best_score": getattr(assessment, "best_score", None),
            "hits": _sanitize_sources(sources, mode=mode, raw_hits=hits) or [],
        }

    return {
        "content_mode": mode,
        # 即使关闭正文，也能通过哈希/长度判断本次实际使用的提示词版本
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "system_prompt_len": len(system_prompt),
        "system_prompt": system_text,
        "history_messages": history_messages,
        "rewrite": rewrite_out,
        "retrieval": retrieval_out,
        "grounding": {
            "enabled": grounding,
            "no_evidence_note": no_evidence_note,
            "abstained": abstained,
        },
        # 初始分配与每次 ModelRequest 的 Guard 统计分开记录（只进审计 JSON）
        "context": context_stats,
        "guard": guard_stats,
        "redacted": system_hit,
        "truncated": False,
    }


def build_audit_steps(
    steps: list[dict] | None,
    tool_inputs: dict[str, Any] | None,
    *,
    mode: str,
) -> list[dict] | None:
    """审计专用步骤：在现有 steps 上合并工具参数，并按内容模式裁剪。"""
    if not steps:
        return None
    settings = get_settings()
    tool_limit = _limit(mode, settings.ai_audit_max_tool_chars)
    inputs = tool_inputs or {}
    out: list[dict] = []
    for step in steps:
        step_id = step.get("step_id")
        raw_input = inputs.get(step_id) if step_id else None
        out.append(
            {
                "step_id": step_id,
                "kind": step.get("kind"),
                "name": step.get("name"),
                "capability": step.get("capability"),
                "status": step.get("status"),
                "cost_ms": step.get("cost_ms"),
                "reasoning_offset": step.get("reasoning_offset"),
                "sources": _sanitize_sources(step.get("sources"), mode=mode),
                "output": sanitize_text(
                    step.get("output"), mode=mode, limit=tool_limit
                )[0],
                "result": _sanitize_json(step.get("result"), mode=mode, limit=tool_limit),
                "input": _sanitize_json(
                    _parse_tool_input(raw_input), mode=mode, limit=tool_limit
                ),
            }
        )
    return out


def enforce_snapshot_size(
    prompt_snapshot: dict,
    steps: list[dict] | None,
    *,
    mode: str,
) -> tuple[dict, list[dict] | None]:
    """把整条快照压到配置上限内；裁剪顺序固定，便于复现。"""
    settings = get_settings()
    max_bytes = settings.ai_audit_max_snapshot_bytes

    def size_of() -> int:
        return len(
            orjson.dumps(
                {"prompt_snapshot": prompt_snapshot, "steps": steps},
                default=str,
            )
        )

    if size_of() <= max_bytes:
        return prompt_snapshot, steps

    prompt_snapshot["truncated"] = True

    # 1) 丢弃检索片段正文
    retrieval = prompt_snapshot.get("retrieval") or {}
    for hit in retrieval.get("hits") or []:
        if isinstance(hit, dict):
            hit["content"] = None
    if size_of() <= max_bytes:
        return prompt_snapshot, steps

    # 2) 丢弃工具参数/输出/结构化结果
    for step in steps or []:
        step["input"] = None
        step["output"] = None
        step["result"] = None
        for source in step.get("sources") or []:
            if isinstance(source, dict):
                source["content"] = None
    if size_of() <= max_bytes:
        return prompt_snapshot, steps

    # 3) 截断 system prompt
    system_prompt = prompt_snapshot.get("system_prompt")
    if isinstance(system_prompt, str):
        prompt_snapshot["system_prompt"] = system_prompt[:2000] + _TRUNCATED_MARK
    if size_of() <= max_bytes:
        return prompt_snapshot, steps

    # 4) 丢弃 system prompt 与改写原文
    prompt_snapshot["system_prompt"] = None
    rewrite = prompt_snapshot.get("rewrite")
    if isinstance(rewrite, dict):
        rewrite["original"] = None
        rewrite["rewritten"] = None
    if size_of() <= max_bytes:
        return prompt_snapshot, steps

    # 5) 最后丢弃步骤明细，只保留计数
    return prompt_snapshot, None
