"""RAG 评测报告渲染与人工复核表（纯字符串，无 I/O）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.modules.ai.rag.evaluation import DEFAULT_KS, EvalReport, ReportDiff


def render_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], *, indent: str = "  ") -> str:
    """极简等宽表格（不引第三方依赖）；行长度不足时按空串补齐。"""
    width = len(headers)
    cells = [[str(cell) for cell in row][:width] + [""] * max(0, width - len(row)) for row in rows]
    widths = [len(str(headers[i])) for i in range(width)]
    for row in cells:
        for index in range(width):
            widths[index] = max(widths[index], len(row[index]))
    lines = [
        indent + "  ".join(str(headers[i]).ljust(widths[i]) for i in range(width)),
        indent + "  ".join("-" * widths[i] for i in range(width)),
    ]
    lines.extend(indent + "  ".join(row[i].ljust(widths[i]) for i in range(width)) for row in cells)
    return "\n".join(lines)


def render_summary(report: EvalReport, *, ks: Sequence[int] = DEFAULT_KS) -> str:
    """单次运行的指标摘要（整体 + 分类 + 无答案题观测 + 原始问题对照）。"""
    lines: list[str] = ["检索层指标（macro）"]
    overall = (report.retrieval or {}).get("overall") or {}
    keys = [f"hit@{k}" for k in ks] + [f"evidence_recall@{k}" for k in ks] + ["mrr"]
    lines.append(render_table(["指标", "值"], [[key, _fmt(overall.get(key))] for key in keys if key in overall]))

    by_category = (report.retrieval or {}).get("by_category") or {}
    if by_category:
        lines.append("按分类（hit@5 / evidence_recall@5 / mrr / 题数）")
        lines.append(
            render_table(
                ["分类", "hit@5", "evid@5", "mrr", "题数"],
                [
                    [
                        category,
                        _fmt(scores.get("hit@5")),
                        _fmt(scores.get("evidence_recall@5")),
                        _fmt(scores.get("mrr")),
                        str(int(scores.get("_count", 0))),
                    ]
                    for category, scores in by_category.items()
                ],
            )
        )

    no_answer = (report.retrieval or {}).get("no_answer") or {}
    if no_answer:
        lines.append("无答案题（不参与 Recall，仅观测：理想情况是零命中率高）")
        lines.append(
            render_table(
                ["题数", "零命中率", "低相关率"],
                [
                    [
                        str(int(no_answer.get("count", 0))),
                        _fmt(no_answer.get("no_hits_rate")),
                        _fmt(no_answer.get("low_relevance_rate")),
                    ]
                ],
            )
        )

    raw_overall = (report.retrieval or {}).get("raw_overall") or {}
    if raw_overall and any(raw_overall.get(key) != overall.get(key) for key in keys):
        lines.append("原始问题口径对照（改写前 vs 线上；仅对有历史的题可能有差异）")
        lines.append(
            render_table(
                ["指标", "原始问题", "线上"],
                [[key, _fmt(raw_overall.get(key)), _fmt(overall.get(key))] for key in keys if key in overall],
            )
        )

    if report.answers:
        lines.append("答案层指标（宏观）")
        lines.append(
            render_table(
                ["指标", "值"],
                [[name, _fmt(value)] for name, value in (report.answers.get("overall") or {}).items()],
            )
        )
    return "\n".join(lines)


def render_diff(diff: ReportDiff) -> str:
    """基线对比的结果（指标 delta + 逐题改善/回归清单）。"""
    lines = ["指标对比（baseline → current）"]
    lines.append(
        render_table(
            ["指标", "baseline", "current", "delta", ""],
            [
                [
                    delta.name,
                    _fmt(delta.baseline),
                    _fmt(delta.current),
                    _fmt(delta.delta, signed=True),
                    _arrow(delta.direction),
                ]
                for delta in diff.metric_deltas
            ],
        )
    )
    if diff.regressed_questions:
        lines.append(f"回归题目（{len(diff.regressed_questions)}）")
        lines.append(
            render_table(
                ["题目", "分类", "指标", "baseline", "current"],
                [
                    [c.question_id, c.category, c.metric, _fmt(c.baseline), _fmt(c.current)]
                    for c in diff.regressed_questions[:20]
                ],
            )
        )
    if diff.improved_questions:
        lines.append(f"改善题目（{len(diff.improved_questions)}）")
        lines.append(
            render_table(
                ["题目", "分类", "指标", "baseline", "current"],
                [
                    [c.question_id, c.category, c.metric, _fmt(c.baseline), _fmt(c.current)]
                    for c in diff.improved_questions[:20]
                ],
            )
        )
    if diff.added_questions or diff.removed_questions:
        lines.append(
            f"新增题目 {len(diff.added_questions)} / 移除题目 {len(diff.removed_questions)}"
        )
    return "\n".join(lines)


def _fmt(value: Any, *, signed: bool = False) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):  # pragma: no cover - 报告里只会有数值
        return str(value)
    return f"{number:+.3f}" if signed else f"{number:.3f}"


def _arrow(direction: str) -> str:
    return {"improved": "▲", "regressed": "▼", "unchanged": "=", "added": "new", "removed": "gone"}.get(
        direction, ""
    )


# 人工结论列允许的取值（其它值视为未填，避免自由文本污染统计）
REVIEW_PASS = "通过"
REVIEW_FAIL = "不通过"
REVIEW_UNSURE = "存疑"
REVIEW_VERDICTS = (REVIEW_PASS, REVIEW_FAIL, REVIEW_UNSURE)

# 复核表列名（生成与解析共用，改名会同时影响两边）
REVIEW_ID_COLUMN = "题号"
REVIEW_VERDICT_COLUMN = "人工结论"

# 复核表里「实际答案」列的截断长度（表格要能看，不能塞进整段回答）
REVIEW_ANSWER_LIMIT = 300


def _clip(value: Any, limit: int) -> str:
    """按长度截断（供复核表控制列宽）；转义交给 `render_markdown_table`，勿重复处理。"""
    text = str(value if value is not None else "")
    return text[:limit] + "…" if limit and len(text) > limit else text


def _cell(value: Any) -> str:
    """单元格转义：换行压成空格、`|` 转义，避免破坏 Markdown 表格结构。"""
    return str(value if value is not None else "").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def render_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """生成 Markdown 表格（单元格已转义）。"""
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [_cell(cell) for cell in row]
        cells += [""] * (len(headers) - len(cells))
        lines.append("| " + " | ".join(cells[: len(headers)]) + " |")
    return "\n".join(lines)


def render_review_markdown(report: EvalReport) -> str:
    """生成人工复核表：每题一行，含自动指标与**留空的「人工结论」列**。

    为什么必须有人工一列：自动指标都是**确定性 proxy**（要点命中率、引用合法性、拒答措辞），
    它们能拦住明显退化，但判断不了「答得对不对、全不全」。人工填完 `通过` / `不通过` / `存疑`
    后用 `parse_review_markdown()` + `summarize_review()` 汇总。
    """
    rows: list[list[Any]] = []
    for record in report.per_question:
        retrieval = record.get("retrieval") or {}
        answer = record.get("answer") or {}
        citations = answer.get("citations") or {}
        rows.append(
            [
                record.get("id", ""),
                record.get("category", ""),
                _clip(record.get("question", ""), 120),
                _clip(record.get("expected_answer", ""), 120),
                _clip(answer.get("answer", ""), REVIEW_ANSWER_LIMIT),
                _fmt(retrieval.get("hit@5")) if retrieval else "-",
                _fmt(answer.get("correctness")) if answer else "-",
                "是" if citations.get("has_citation") else "否",
                "" if not citations else ("-" if not citations.get("invalid_cited") else "有编造"),
                "",  # 人工结论（留空待填）
                "",  # 备注
            ]
        )
    headers = [
        REVIEW_ID_COLUMN,
        "分类",
        "问题",
        "期望答案",
        "实际答案",
        "hit@5",
        "要点命中",
        "有引用",
        "引用审计",
        REVIEW_VERDICT_COLUMN,
        "备注",
    ]
    title = "# RAG 人工复核表\n\n"
    hint = (
        f"> 填写 `{REVIEW_VERDICT_COLUMN}` 列（`{REVIEW_PASS}` / `{REVIEW_FAIL}` / "
        f"`{REVIEW_UNSURE}`），然后用 `--review-load <本文件>` 汇总通过率。\n"
        f"> 自动列仅供参考：`hit@5` / `要点命中` 是确定性 proxy。\n\n"
    )
    return title + hint + render_markdown_table(headers, rows) + "\n"


def parse_review_markdown(text: str) -> dict[str, str]:
    """回读人工复核表 → `{题目 id: 人工结论}`（只收 `通过`/`不通过`/`存疑`，其余视为未填）。"""
    header: list[str] | None = None
    verdicts: dict[str, str] = {}
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if all(set(cell) <= {"-", ":"} and cell for cell in cells):
            continue  # 分隔行
        if REVIEW_ID_COLUMN not in header or REVIEW_VERDICT_COLUMN not in header:
            continue
        question_id = cells[header.index(REVIEW_ID_COLUMN)].replace("\\|", "|")
        verdict = cells[header.index(REVIEW_VERDICT_COLUMN)].replace("\\|", "|")
        if question_id and verdict in REVIEW_VERDICTS:
            verdicts[question_id] = verdict
    return verdicts


def summarize_review(verdicts: Mapping[str, str]) -> dict[str, Any]:
    """汇总人工复核：各结论计数 + 通过率（**未填的题不计入分母**）。"""
    counts = dict.fromkeys(REVIEW_VERDICTS, 0)
    for verdict in verdicts.values():
        if verdict in counts:
            counts[verdict] += 1
    filled = sum(counts.values())
    return {
        "filled": filled,
        "pass": counts[REVIEW_PASS],
        "fail": counts[REVIEW_FAIL],
        "unsure": counts[REVIEW_UNSURE],
        "pass_rate": (counts[REVIEW_PASS] / filled) if filled else None,
    }
