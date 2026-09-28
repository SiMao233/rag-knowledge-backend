"""RAG 检索失败归因：把「没命中」拆成「未召回」与「召回但排后」（**纯函数，无 I/O**）。

定位：`evaluation.py` 回答「好还是坏」（指标），本模块回答「**为什么坏**」（方向）。

只读 `evals/runs/*.json` 里的逐题明细、**不重新检索**，因此离线可跑（秒级，不需要
MySQL / Qdrant / embedding / 模型网关），可复算任意历史报告，且判定口径与报告里的
`hit@K` 严格一致（都用「首个命中证据的排名」）。

四分类（`first_rank` = 首个命中证据的排名，1-based）：

    first_rank <= top_k                 → ok                 命中（top_k = 线上 rag_top_k）
    first_rank >  top_k                 → ranked_low         **召回但排后**（排序问题）
    first_rank 缺失 且 hit_count > 0    → not_in_candidates  池里有别的片段，但目标证据不在
    first_rank 缺失 且 hit_count == 0   → no_candidates      **完全未召回**（连候选都没有）

子归因（`Cause`）进一步指出**该拧哪个旋钮** —— 这是本模块的核心价值：

    ranked_low        → rerankable（开 Reranker）/ beyond_pool（先放大 rag_candidate_k）
    not_in_candidates → threshold_filtered（查阈值，**加检索通道无效**）
                        / pool_too_small（放大 fetch_k）/ pool_exhausted（**真召回不足**）
    no_candidates     → empty（排查链路）

配置层前置提示（`advisories()`）**先于**逐题归因输出。这层不是装饰：实测曾把「纯指代题
失败」一律判成 `threshold_filtered` 并建议调阈值，真因却是 Query Rewrite 关闭 ——
只看逐题归因会得出**方向相反**的结论。

⚠️ 两个口径前提：
1. 归因用**报告 `meta.config` 里的当时配置**，不是当前 `.env` —— 否则「用今天的配置
   诊断昨天的报告」会得出方向错误的结论；
2. 评测时 `rag_top_k` 被临时放大到 `EVAL_TOP_K`(=10)，故报告里是 top-10 完整排序，
   而线上只取 `rag_top_k`(=4)。本模块正是拿这份排序推断「线上那 4 条会不会漏」，
   所以 `top_k` 必须用线上值（默认读 `meta.config`，可用 `--top-k` 覆盖）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.modules.ai.rag.evaluation import Category, EvalReport

# 报告里逐题命中明细的条数上限（`eval_runner.HIT_DETAIL_LIMIT`）。
# `hit_count` 达到该值时说明「可能还有更多没记下来」→ 归因需标注不确定性。
DEFAULT_DETAIL_LIMIT = 10

# 线上检索默认值（报告 meta 缺失时的兜底，与 config.py 的默认值一致）
DEFAULT_TOP_K = 4
DEFAULT_CANDIDATE_K = 30
DEFAULT_SCORE_THRESHOLD = 0.3


class FailureKind(StrEnum):
    """失败大类（第一层：决定「该动召回层还是精排层」）。"""

    OK = "ok"
    RANKED_LOW = "ranked_low"
    NOT_IN_CANDIDATES = "not_in_candidates"
    NO_CANDIDATES = "no_candidates"
    SKIPPED = "skipped"


class Cause(StrEnum):
    """失败子归因（第二层：决定「该拧哪个旋钮」）。"""

    RERANKABLE = "rerankable"
    BEYOND_POOL = "beyond_pool"
    THRESHOLD_FILTERED = "threshold_filtered"
    POOL_EXHAUSTED = "pool_exhausted"
    POOL_TOO_SMALL = "pool_too_small"
    EMPTY = "empty"


KIND_LABEL: dict[str, str] = {
    FailureKind.OK.value: "命中",
    FailureKind.RANKED_LOW.value: "召回但排后",
    FailureKind.NOT_IN_CANDIDATES.value: "候选池内无目标证据",
    FailureKind.NO_CANDIDATES.value: "完全未召回",
    FailureKind.SKIPPED.value: "不参与检索（无答案题）",
}

# 展示顺序：正常 → 排后 → 池内无目标 → 完全未召回 → 不参与（由轻到重，便于扫读）
FAILURE_KIND_ORDER: tuple[str, ...] = (
    FailureKind.OK.value,
    FailureKind.RANKED_LOW.value,
    FailureKind.NOT_IN_CANDIDATES.value,
    FailureKind.NO_CANDIDATES.value,
    FailureKind.SKIPPED.value,
)

# 子归因展示顺序：**按建议的「成本从低到高」排**，让最省事的动作先被看到
CAUSE_ORDER: tuple[str, ...] = (
    Cause.RERANKABLE.value,
    Cause.THRESHOLD_FILTERED.value,
    Cause.BEYOND_POOL.value,
    Cause.POOL_TOO_SMALL.value,
    Cause.POOL_EXHAUSTED.value,
    Cause.EMPTY.value,
)

# 每条建议都指向**一个可立即执行的动作**，且尽量落在既有配置项上（不引入新基础设施）。
CAUSE_ADVICE: dict[str, str] = {
    Cause.RERANKABLE.value: (
        "开 Reranker（RAG_RERANK_ENABLED=true）：证据已在候选池内，精排有机会把它提到 top_k —— "
        "这是零代码改动、收益最直接的一条。"
    ),
    Cause.BEYOND_POOL.value: (
        "先放大候选池（RAG_CANDIDATE_K）：证据排位超出候选池，Reranker 只能排池内条目、救不回来。"
    ),
    Cause.THRESHOLD_FILTERED.value: (
        "查 RAG_SCORE_THRESHOLD：候选池明显没填满，疑似被相似度阈值砍掉（**这不是召回能力问题**，"
        "加 BM25 / 换检索器都不会有效）。建议先打印实际分数分布再定阈值。"
    ),
    Cause.POOL_EXHAUSTED.value: (
        "候选池已满仍无目标证据 → 这才是**真的召回能力不足**，也是唯一值得考虑加检索通道"
        "（如 BM25 / FULLTEXT ngram）的场景。⚠️ 先跑 scripts/rag_index_audit.py 确认目标文档"
        "确实已 parsed 且向量存在。"
    ),
    Cause.POOL_TOO_SMALL.value: (
        "放大过取条数（RAG_VECTOR_FETCH_K / RAG_KEYWORD_TOP_K）：候选池没填满就结束了，"
        "说明上游捞得太少（也可能是阈值顺手砍掉了尾巴，配合 threshold_filtered 一起看）。"
    ),
    Cause.EMPTY.value: (
        "检索链路返回零候选 → 优先排查非检索因素：知识库是否启用、文档是否已 parsed、"
        "Qdrant 是否可达、embedding 是否报错。可跑 scripts/rag_eval.py 复现并看日志。"
        "（纯指代题在 Query Rewrite 关闭时零候选属预期，先开改写再看。）"
    ),
}


@dataclass(frozen=True)
class DiagnosisContext:
    """归因时使用的「那次评测」的配置快照（全部来自报告 meta，不从当前 `.env` 读）。"""

    top_k: int = DEFAULT_TOP_K
    candidate_k: int = DEFAULT_CANDIDATE_K
    detail_limit: int = DEFAULT_DETAIL_LIMIT
    rerank_enabled: bool = False
    hybrid_enabled: bool = True
    query_rewrite_enabled: bool = False
    score_threshold: float = DEFAULT_SCORE_THRESHOLD

    @classmethod
    def from_report(
        cls,
        report: EvalReport,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> DiagnosisContext:
        """从报告 meta 还原当时的配置；`top_k` / `candidate_k` 可显式覆盖。"""
        meta = report.meta or {}
        raw_config = meta.get("config")
        config = raw_config if isinstance(raw_config, Mapping) else {}
        # 明细上限：评测时的 top_k 与 HIT_DETAIL_LIMIT 取小（报告只记前 N 条）
        eval_top_k = _as_int(meta.get("eval_top_k"), DEFAULT_DETAIL_LIMIT)
        return cls(
            top_k=top_k if top_k is not None else _as_int(config.get("rag_top_k"), DEFAULT_TOP_K),
            candidate_k=(
                candidate_k
                if candidate_k is not None
                else _as_int(config.get("rag_candidate_k"), DEFAULT_CANDIDATE_K)
            ),
            detail_limit=max(1, min(eval_top_k, DEFAULT_DETAIL_LIMIT)),
            rerank_enabled=bool(config.get("rag_rerank_enabled")),
            hybrid_enabled=bool(config.get("rag_hybrid_enabled")),
            query_rewrite_enabled=bool(config.get("rag_query_rewrite_enabled")),
            score_threshold=_as_float(config.get("rag_score_threshold"), DEFAULT_SCORE_THRESHOLD),
        )

    def describe(self) -> str:
        """一行配置摘要（写进报告头，避免脱离上下文解读归因）。"""
        return (
            f"top_k={self.top_k} candidate_k={self.candidate_k} "
            f"rerank={'on' if self.rerank_enabled else 'off'} "
            f"hybrid={'on' if self.hybrid_enabled else 'off'} "
            f"rewrite={'on' if self.query_rewrite_enabled else 'off'} "
            f"score_threshold={self.score_threshold:g}"
        )


def _as_int(value: Any, default: int) -> int:
    """宽松取整（脏值一律回退默认值，归因不能因为元数据脏就崩）。"""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    """宽松取浮点（同上）。"""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def first_evidence_rank(hits: Sequence[Mapping[str, Any]] | None) -> int | None:
    """首个命中**任一**证据的片段排名（1-based）；无命中返回 None（纯函数）。

    直接用报告里已算好的 `hits[].matched_evidence`（而非重新比对证据字符串），
    以保证归因口径与报告里的 `hit@K` 严格一致。
    """
    for index, hit in enumerate(hits or [], start=1):
        if not isinstance(hit, Mapping):
            continue
        if hit.get("matched_evidence"):
            rank = _as_int(hit.get("rank"), index)
            return rank if rank > 0 else index
    return None


def _doc_recall(
    hits: Sequence[Mapping[str, Any]] | None,
    expected_documents: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """返回 (期望文档, 其中出现在候选池的)。只比对 `document_name`，不追各检索路。

    判断「期望文档是不是压根没被召回」用文档名已足够；按检索路细分需要报告额外记录
    `retrievers`，而那个收益不足以支撑一个字段（实测：靠「文档没进池」已能定位语料被删）。
    """
    expected = tuple(name for name in expected_documents if name)
    if not expected:
        return (), ()
    wanted = set(expected)
    recalled: list[str] = []
    for hit in hits or []:
        if not isinstance(hit, Mapping):
            continue
        name = str(hit.get("document_name") or "")
        if name in wanted and name not in recalled:
            recalled.append(name)
    return expected, tuple(recalled)


@dataclass(frozen=True)
class DiagnosedQuestion:
    """单题归因结果（`expected_documents` 仅在传了数据集时非空）。"""

    id: str
    category: str
    kind: str
    cause: str | None
    first_rank: int | None
    hit_count: int
    detail_truncated: bool
    low_relevance: bool
    question: str = ""
    expected_documents: tuple[str, ...] = ()
    recalled_documents: tuple[str, ...] = ()

    @property
    def failed(self) -> bool:
        """是否属于「没进 top_k」的失败题（ok / skipped 不算）。"""
        return self.kind not in (FailureKind.OK.value, FailureKind.SKIPPED.value)

    @property
    def doc_missed_all(self) -> bool:
        """期望文档一条都没进候选池（需传数据集才有意义）。"""
        return bool(self.expected_documents) and not self.recalled_documents


def _looks_threshold_filtered(record: Mapping[str, Any], ctx: DiagnosisContext) -> bool:
    """疑似被 `rag_score_threshold` 砍掉（启发式）。

    两个信号：① 报告明确判了低相关（有候选但分数不达标）；② 候选池明显没填满。
    阈值关闭时一律不判（此时「池子没满」只说明上游捞得少）。
    """
    if ctx.score_threshold <= 0:
        return False
    if bool(record.get("low_relevance")):
        return True
    return int(record.get("hit_count") or 0) < ctx.detail_limit


def _classify(
    record: Mapping[str, Any], ctx: DiagnosisContext
) -> tuple[str, str | None, int | None, bool]:
    """返回 (kind, cause, first_rank, detail_truncated)。"""
    if bool(record.get("abstain_expected")):
        # 无答案题没有证据可算 Recall（报告里 retrieval 为 null），不参与归因
        return FailureKind.SKIPPED.value, None, None, False

    hits = record.get("hits") or []
    hit_count = _as_int(record.get("hit_count"), len(hits))
    # `hit_count` 达到明细上限 → 可能还有更多命中没被记下来（归因需标注不确定性）
    truncated = hit_count >= ctx.detail_limit
    rank = first_evidence_rank(hits)

    if rank is not None:
        if rank <= ctx.top_k:
            return FailureKind.OK.value, None, rank, truncated
        # 召回但排后：能否被 Reranker 救回，取决于它是否落在候选池范围内
        cause = Cause.RERANKABLE.value if rank <= ctx.candidate_k else Cause.BEYOND_POOL.value
        return FailureKind.RANKED_LOW.value, cause, rank, truncated

    if hit_count <= 0:
        return FailureKind.NO_CANDIDATES.value, Cause.EMPTY.value, None, truncated

    if _looks_threshold_filtered(record, ctx):
        return FailureKind.NOT_IN_CANDIDATES.value, Cause.THRESHOLD_FILTERED.value, None, truncated
    if truncated:
        # 池子已满仍无目标 → 保守判为召回能力不足（明细已看不全，无法断言「一定没有」）
        return FailureKind.NOT_IN_CANDIDATES.value, Cause.POOL_EXHAUSTED.value, None, truncated
    return FailureKind.NOT_IN_CANDIDATES.value, Cause.POOL_TOO_SMALL.value, None, truncated


def diagnose_question(
    record: Mapping[str, Any],
    ctx: DiagnosisContext,
    *,
    expected_documents: Sequence[str] = (),
) -> DiagnosedQuestion:
    """对单题归因（纯函数）。`expected_documents` 来自 Golden Dataset（可选）。"""
    kind, cause, rank, truncated = _classify(record, ctx)
    hits = record.get("hits") or []
    expected, recalled = _doc_recall(hits, expected_documents)
    return DiagnosedQuestion(
        id=str(record.get("id") or ""),
        category=str(record.get("category") or "unknown"),
        kind=kind,
        cause=cause,
        first_rank=rank,
        hit_count=_as_int(record.get("hit_count"), len(hits)),
        detail_truncated=truncated,
        low_relevance=bool(record.get("low_relevance")),
        question=str(record.get("question") or ""),
        expected_documents=expected,
        recalled_documents=recalled,
    )


@dataclass(frozen=True)
class Advisory:
    """配置层面的前置事实（在解读归因**之前**先排除「开关没开」这类假问题）。"""

    code: str
    message: str
    question_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiagnosisReport:
    """一次归因的完整结果。"""

    context: DiagnosisContext
    questions: tuple[DiagnosedQuestion, ...] = ()
    source: str = ""
    dataset_loaded: bool = False

    @property
    def evaluated(self) -> tuple[DiagnosedQuestion, ...]:
        """参与检索指标判定的题（排除无答案题）。"""
        return tuple(q for q in self.questions if q.kind != FailureKind.SKIPPED.value)

    @property
    def failures(self) -> tuple[DiagnosedQuestion, ...]:
        """未进 top_k 的题（ranked_low / not_in_candidates / no_candidates）。"""
        return tuple(q for q in self.evaluated if q.failed)

    def kind_counts(self) -> dict[str, int]:
        """各失败大类计数（含 ok / skipped，便于算占比）。"""
        counts: dict[str, int] = {}
        for question in self.questions:
            counts[question.kind] = counts.get(question.kind, 0) + 1
        return counts

    def cause_counts(self) -> dict[str, int]:
        """各子归因计数（只统计失败题）。"""
        counts: dict[str, int] = {}
        for question in self.failures:
            if question.cause:
                counts[question.cause] = counts.get(question.cause, 0) + 1
        return counts

    def recall_summary(self) -> dict[str, float]:
        """两类失败的占比（分母 = 参与检索的题数）—— 本模块要回答的核心问题。

        - `not_recalled_rate`：候选池里根本没有目标证据（含池内有别的片段的情况）
        - `ranked_low_rate`：召回了但排在 top_k 之外
        """
        total = len(self.evaluated)
        if not total:
            return {"evaluated": 0.0, "not_recalled_rate": 0.0, "ranked_low_rate": 0.0}
        not_recalled = sum(
            1
            for q in self.evaluated
            if q.kind in (FailureKind.NOT_IN_CANDIDATES.value, FailureKind.NO_CANDIDATES.value)
        )
        ranked_low = sum(1 for q in self.evaluated if q.kind == FailureKind.RANKED_LOW.value)
        return {
            "evaluated": float(total),
            "not_recalled_rate": not_recalled / total,
            "ranked_low_rate": ranked_low / total,
        }

    def advisories(self) -> tuple[Advisory, ...]:
        """配置层前置提示：把「开关没开」「索引可能有问题」排在逐题归因之前。

        每条都基于**报告记录的配置**与**逐题观测**的交叉验证，并引用实测数据支撑 ——
        避免把「没开开关」误诊成「召回能力不足」（后者才是加检索通道的理由）。
        """
        ctx = self.context
        failed = self.failures
        out: list[Advisory] = []

        anaphora = tuple(q.id for q in failed if q.category == Category.ANAPHORA.value)
        # 纯指代题在改写关闭时零候选是**预期**（由下条提示解释），不该报成「文档没进池」
        explained = set(anaphora) if not ctx.query_rewrite_enabled else set()
        if anaphora and not ctx.query_rewrite_enabled:
            out.append(
                Advisory(
                    code="rewrite_off_with_anaphora",
                    message=(
                        "Query Rewrite 关闭，但失败题里含**纯指代题**（如「那这个怎么办？」）。"
                        "这类题在改写前几乎不可能命中（实测 anaphora hit@5 0.40 → 0.80）→ "
                        "先开 RAG_QUERY_REWRITE_ENABLED，再评估其他手段。"
                    ),
                    question_ids=anaphora,
                )
            )

        ranked_low = tuple(q.id for q in failed if q.kind == FailureKind.RANKED_LOW.value)
        if ranked_low and not ctx.rerank_enabled:
            out.append(
                Advisory(
                    code="rerank_off_with_ranked_low",
                    message=(
                        "Reranker 关闭，但存在**召回但排后**的题（证据已在候选池内）→ "
                        "开 RAG_RERANK_ENABLED 是零代码改动的直接收益（实测 hit@1 0.735 → 0.853、"
                        "mrr 0.805 → 0.873，且不改变 hit@10）。"
                    ),
                    question_ids=ranked_low,
                )
            )

        missed_all = tuple(q.id for q in failed if q.doc_missed_all and q.id not in explained)
        if self.dataset_loaded and missed_all:
            out.append(
                Advisory(
                    code="target_doc_not_recalled",
                    message=(
                        "这些题的**期望文档完全没有出现在候选池里**（不是排序问题）→ "
                        "先跑 scripts/rag_index_audit.py 确认文档仍存在且已 parsed、向量存在、"
                        "知识库已启用；若语料被删改，需同步更新 Golden Dataset。"
                    ),
                    question_ids=missed_all,
                )
            )

        filtered = tuple(q.id for q in failed if q.cause == Cause.THRESHOLD_FILTERED.value)
        if filtered and ctx.score_threshold > 0:
            out.append(
                Advisory(
                    code="threshold_on_with_unfilled_pool",
                    message=(
                        f"RAG_SCORE_THRESHOLD={ctx.score_threshold:g} 且失败题候选池未填满 → "
                        "候选可能被阈值砍掉了（文本 embedding 余弦普遍偏低）。先打印实际分数分布"
                        "再定阈值 —— 阈值问题**加 BM25 / 换检索器都不会有效**。"
                    ),
                    question_ids=filtered,
                )
            )
        return tuple(out)


def diagnose_report(
    report: EvalReport,
    *,
    top_k: int | None = None,
    candidate_k: int | None = None,
    questions: Mapping[str, Any] | None = None,
    source: str = "",
) -> DiagnosisReport:
    """对整个报告做失败归因（纯函数）。

    `questions` 是 `{id: GoldenQuestion}` 映射（来自 `load_golden_file`），用于取
    `expected_source` 判断「期望文档是否进过候选池」；不传则跳过该项（其余归因不受影响）。
    """
    ctx = DiagnosisContext.from_report(report, top_k=top_k, candidate_k=candidate_k)
    lookup = questions or {}
    diagnosed: list[DiagnosedQuestion] = []
    for record in report.per_question or []:
        if not isinstance(record, Mapping):
            continue
        question = lookup.get(str(record.get("id") or ""))
        expected_documents = tuple(getattr(question, "expected_source", ()) or ())
        diagnosed.append(diagnose_question(record, ctx, expected_documents=expected_documents))
    return DiagnosisReport(
        context=ctx,
        questions=tuple(diagnosed),
        source=source,
        dataset_loaded=bool(lookup),
    )


# ---- 渲染 ----


def _share(count: int, total: int) -> str:
    return f"{count / total:6.1%}" if total else "     -"


def render_diagnosis(diagnosis: DiagnosisReport, *, limit: int = 0) -> str:
    """渲染可读报告（`limit > 0` 时附上失败题的逐题明细）。"""
    ctx = diagnosis.context
    lines: list[str] = ["RAG 检索失败归因（未召回 vs 召回但排后）"]
    lines.append(f"  报告：{diagnosis.source or '(内存)'}")
    lines.append(f"  配置：{ctx.describe()}")
    lines.append(
        f"  数据集：{'已加载（含期望文档比对）' if diagnosis.dataset_loaded else '未加载（跳过期望文档比对）'}"
    )

    evaluated = diagnosis.evaluated
    skipped = len(diagnosis.questions) - len(evaluated)
    lines.append(
        f"  参评：{len(evaluated)} 题" + (f"（另有 {skipped} 题无答案题不参与）" if skipped else "")
    )

    advisories = diagnosis.advisories()
    if advisories:
        lines.append("")
        lines.append("配置层前置提示（**先看这里**，再读下面的逐类归因）：")
        for item in advisories:
            lines.append(f"  ▸ [{item.code}] {item.message}")
            if item.question_ids:
                shown = ", ".join(item.question_ids[:12])
                lines.append(f"    题目：{shown}" + (" …" if len(item.question_ids) > 12 else ""))

    counts = diagnosis.kind_counts()
    total_all = len(diagnosis.questions)
    lines.append("")
    lines.append("失败分布：")
    lines.append(f"  {'大类':<26}{'数量':>6}{'占比':>9}  说明")
    for kind in FAILURE_KIND_ORDER:
        count = counts.get(kind, 0)
        if count == 0:
            continue
        marker = " " if kind in (FailureKind.OK.value, FailureKind.SKIPPED.value) else "⚠"
        lines.append(
            f"  {marker}{kind:<25}{count:>6}{_share(count, total_all):>9}"
            f"  {KIND_LABEL.get(kind, kind)}"
        )

    recall = diagnosis.recall_summary()
    lines.append("")
    lines.append(
        f"未召回率 {recall['not_recalled_rate']:.1%}　"
        f"召回但排后率 {recall['ranked_low_rate']:.1%}"
        f"（分母 = {int(recall['evaluated'])} 题）"
    )

    causes = diagnosis.cause_counts()
    if causes:
        lines.append("")
        lines.append("可操作性归因（按建议分组）：")
        for cause in CAUSE_ORDER:
            count = causes.get(cause, 0)
            if not count:
                continue
            ids = [q.id for q in diagnosis.failures if q.cause == cause]
            lines.append("")
            lines.append(f"  ▸ {cause}（{count} 题）")
            lines.append(f"    建议：{CAUSE_ADVICE.get(cause, '')}")
            lines.append(f"    题目：{', '.join(ids[:12])}" + (" …" if len(ids) > 12 else ""))

    if limit > 0 and diagnosis.failures:
        lines.append("")
        lines.append("逐题明细（失败题）：")
        for question in diagnosis.failures[:limit]:
            rank = question.first_rank if question.first_rank is not None else "未命中"
            note = "（明细已截断，结论不确定）" if question.detail_truncated else ""
            lines.append(
                f"  [{question.kind}] {question.id} ({question.category}) "
                f"rank={rank} hits={question.hit_count} cause={question.cause} {note}"
            )
            if question.question:
                lines.append(f"      Q: {question.question[:80]}")
            if question.expected_documents:
                lines.append(
                    f"      期望文档：{', '.join(question.expected_documents)} → "
                    f"召回 {', '.join(question.recalled_documents) or '无'}"
                )

    truncation = [q.id for q in diagnosis.failures if q.detail_truncated]
    if truncation:
        lines.append("")
        lines.append(
            f"⚠️ {len(truncation)} 题因明细截断（hit_count ≥ {ctx.detail_limit}）无法区分"
            f"「排在更后面」与「压根没召回」，已保守计入召回不足。"
        )

    return "\n".join(lines)
