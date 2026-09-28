"""RAG 失败归因的纯函数单测（**离线可跑**，不需要 MySQL / Qdrant / 模型网关）。

覆盖：四分类判定、六个子归因、配置快照解析（含脏值兜底）、汇总统计、期望文档比对、渲染。
"""

from app.modules.ai.rag.diagnosis import (
    CAUSE_ORDER,
    DEFAULT_CANDIDATE_K,
    Cause,
    DiagnosisContext,
    FailureKind,
    diagnose_question,
    diagnose_report,
    first_evidence_rank,
    render_diagnosis,
)
from app.modules.ai.rag.evaluation import EvalReport

# 默认关阈值：避免 `_looks_threshold_filtered` 的启发式把「池子没满」误判成阈值过滤
NO_THRESHOLD = 0.0


def _ctx(**overrides):
    base = {
        "top_k": 4,
        "candidate_k": 30,
        "detail_limit": 10,
        "score_threshold": NO_THRESHOLD,
    }
    base.update(overrides)
    return DiagnosisContext(**base)


def _hit(rank, *, name="doc-a.txt", matched=(), score=0.5, rerank_score=None):
    return {
        "rank": rank,
        "document_name": name,
        "chunk_id": f"chunk-{rank}",
        "score": score,
        "rerank_score": rerank_score,
        "matched_evidence": list(matched),
    }


def _record(
    qid="q1",
    category="simple_fact",
    *,
    hits=(),
    hit_count=None,
    abstain=False,
    reason="ok",
    low_relevance=False,
):
    hits = list(hits)
    return {
        "id": qid,
        "category": category,
        "question": f"问题 {qid}",
        "abstain_expected": abstain,
        "retrieval": None if abstain else {"hit@5": 1.0},
        "hit_count": len(hits) if hit_count is None else hit_count,
        "no_hits": not hits,
        "reason": reason,
        "low_relevance": low_relevance,
        "detail_k": 5,
        "matched_evidence": [],
        "missing_evidence": [],
        "hits": hits,
    }


def _report(records, *, config=None):
    meta = {"eval_top_k": 10, "tag": "unit", "config": config if config is not None else {}}
    return EvalReport(meta=meta, retrieval={}, answers=None, per_question=list(records))


def _golden(source=("a.txt",)):
    """最小 GoldenQuestion 替身（只用到 expected_source）。"""
    return type("Q", (), {"expected_source": source})()


# ---- first_evidence_rank ----


def test_first_evidence_rank_finds_first_match():
    hits = [_hit(1), _hit(2), _hit(3, matched=["证据句"]), _hit(4, matched=["证据句"])]
    assert first_evidence_rank(hits) == 3


def test_first_evidence_rank_none_when_no_match():
    assert first_evidence_rank([_hit(1), _hit(2)]) is None
    assert first_evidence_rank([]) is None
    assert first_evidence_rank(None) is None


def test_first_evidence_rank_falls_back_to_index_without_rank_field():
    """明细缺 rank 字段时按顺序兜底（防御脏数据）。"""
    hits = [{"matched_evidence": []}, {"matched_evidence": ["证据句"]}]
    assert first_evidence_rank(hits) == 2


def test_first_evidence_rank_ignores_non_mapping_items():
    assert first_evidence_rank([None, "x", {"matched_evidence": ["e"]}]) == 3


# ---- 四分类 + 子归因 ----


def test_classify_ok_within_top_k():
    result = diagnose_question(_record(hits=[_hit(2, matched=["e"])]), _ctx())
    assert result.kind == FailureKind.OK.value
    assert result.cause is None
    assert result.first_rank == 2
    assert result.failed is False


def test_classify_ok_boundary_is_inclusive():
    """rank == top_k 仍算命中（top_k 是「取前 N 条」的闭区间）。"""
    result = diagnose_question(_record(hits=[_hit(4, matched=["e"])]), _ctx(top_k=4))
    assert result.kind == FailureKind.OK.value


def test_classify_ranked_low_is_rerankable_inside_candidate_pool():
    result = diagnose_question(_record(hits=[_hit(6, matched=["e"])]), _ctx())
    assert result.kind == FailureKind.RANKED_LOW.value
    assert result.cause == Cause.RERANKABLE.value
    assert result.failed is True


def test_classify_ranked_low_beyond_candidate_pool():
    result = diagnose_question(
        _record(hits=[_hit(9, matched=["e"])]), _ctx(top_k=4, candidate_k=8)
    )
    assert result.kind == FailureKind.RANKED_LOW.value
    assert result.cause == Cause.BEYOND_POOL.value


def test_classify_no_candidates_is_empty():
    result = diagnose_question(_record(hits=[]), _ctx())
    assert result.kind == FailureKind.NO_CANDIDATES.value
    assert result.cause == Cause.EMPTY.value


def test_classify_pool_too_small_when_pool_not_full():
    hits = [_hit(1), _hit(2), _hit(3)]
    result = diagnose_question(_record(hits=hits), _ctx(score_threshold=NO_THRESHOLD))
    assert result.kind == FailureKind.NOT_IN_CANDIDATES.value
    assert result.cause == Cause.POOL_TOO_SMALL.value
    assert result.detail_truncated is False


def test_classify_threshold_filtered_when_low_relevance():
    hits = [_hit(1), _hit(2)]
    record = _record(hits=hits, reason="low_relevance", low_relevance=True)
    result = diagnose_question(record, _ctx(score_threshold=0.3))
    assert result.kind == FailureKind.NOT_IN_CANDIDATES.value
    assert result.cause == Cause.THRESHOLD_FILTERED.value


def test_classify_threshold_disabled_never_reports_threshold():
    """阈值关闭时「池子没满」只说明捞得少，不能甩锅给阈值。"""
    record = _record(hits=[_hit(1)], reason="low_relevance", low_relevance=True)
    result = diagnose_question(record, _ctx(score_threshold=0.0))
    assert result.cause == Cause.POOL_TOO_SMALL.value


def test_classify_pool_exhausted_marks_truncation():
    """hit_count 达到明细上限 → 池子已满且结论带不确定性。"""
    hits = [_hit(index) for index in range(1, 11)]
    result = diagnose_question(_record(hits=hits, hit_count=25), _ctx())
    assert result.kind == FailureKind.NOT_IN_CANDIDATES.value
    assert result.cause == Cause.POOL_EXHAUSTED.value
    assert result.detail_truncated is True


def test_classify_skips_no_answer_questions():
    result = diagnose_question(_record(hits=[], abstain=True), _ctx())
    assert result.kind == FailureKind.SKIPPED.value
    assert result.cause is None
    assert result.failed is False


# ---- 配置快照 ----


def test_context_from_report_reads_meta_config():
    report = _report(
        [],
        config={
            "rag_top_k": 6,
            "rag_candidate_k": 40,
            "rag_rerank_enabled": True,
            "rag_hybrid_enabled": False,
            "rag_query_rewrite_enabled": True,
            "rag_score_threshold": 0.42,
        },
    )
    ctx = DiagnosisContext.from_report(report)
    assert (ctx.top_k, ctx.candidate_k) == (6, 40)
    assert ctx.rerank_enabled is True
    assert ctx.hybrid_enabled is False
    assert ctx.query_rewrite_enabled is True
    assert ctx.score_threshold == 0.42


def test_context_from_report_falls_back_on_missing_or_dirty_meta():
    ctx = DiagnosisContext.from_report(_report([]))
    assert ctx.top_k == 4
    assert ctx.candidate_k == DEFAULT_CANDIDATE_K
    assert ctx.detail_limit == 10

    dirty = EvalReport(meta={"eval_top_k": "abc", "config": {"rag_top_k": None}}, per_question=[])
    assert DiagnosisContext.from_report(dirty).top_k == 4


def test_context_from_report_tolerates_non_mapping_config():
    assert DiagnosisContext.from_report(EvalReport(meta={"config": "oops"}, per_question=[])).top_k == 4


def test_context_override_wins_over_meta():
    report = _report([], config={"rag_top_k": 4, "rag_candidate_k": 30})
    ctx = DiagnosisContext.from_report(report, top_k=8, candidate_k=99)
    assert (ctx.top_k, ctx.candidate_k) == (8, 99)


def test_detail_limit_is_capped_by_hit_detail_limit():
    """报告明细最多记 HIT_DETAIL_LIMIT 条，超出的 eval_top_k 不应放大上限。"""
    report = EvalReport(meta={"eval_top_k": 50, "config": {}}, per_question=[])
    assert DiagnosisContext.from_report(report).detail_limit == 10


# ---- 汇总 ----


def test_diagnose_report_summarizes_kinds_and_recall():
    records = [
        _record("ok-1", hits=[_hit(1, matched=["e"])]),
        _record("low-1", hits=[_hit(7, matched=["e"])]),
        _record("miss-1", hits=[_hit(1), _hit(2)]),
        _record("empty-1", hits=[]),
        _record("skip-1", hits=[], abstain=True),
    ]
    diagnosis = diagnose_report(_report(records), source="unit")

    counts = diagnosis.kind_counts()
    assert counts[FailureKind.OK.value] == 1
    assert counts[FailureKind.RANKED_LOW.value] == 1
    assert counts[FailureKind.NOT_IN_CANDIDATES.value] == 1
    assert counts[FailureKind.NO_CANDIDATES.value] == 1
    assert counts[FailureKind.SKIPPED.value] == 1

    # 无答案题不进分母
    recall = diagnosis.recall_summary()
    assert recall["evaluated"] == 4
    assert recall["not_recalled_rate"] == 0.5
    assert recall["ranked_low_rate"] == 0.25

    assert len(diagnosis.failures) == 3
    assert diagnosis.cause_counts()[Cause.EMPTY.value] == 1


def test_diagnose_report_handles_empty_and_dirty_records():
    assert diagnose_report(_report([])).kind_counts() == {}
    dirty = EvalReport(meta={}, per_question=[{"id": "x"}, "not-a-mapping", {"id": "y"}])
    diagnosis = diagnose_report(dirty)
    assert [q.id for q in diagnosis.questions] == ["x", "y"]
    assert diagnosis.questions[0].kind == FailureKind.NO_CANDIDATES.value


def test_diagnose_report_compares_expected_documents():
    records = [_record("q1", hits=[_hit(6, name="b.txt", matched=["e"])])]
    diagnosis = diagnose_report(_report(records), questions={"q1": _golden(("a.txt", "b.txt"))})
    assert diagnosis.dataset_loaded is True
    question = diagnosis.questions[0]
    assert question.expected_documents == ("a.txt", "b.txt")
    assert question.recalled_documents == ("b.txt",)
    assert question.doc_missed_all is False


def test_doc_missed_all_true_when_no_expected_document_recalled():
    records = [_record("q1", hits=[_hit(1), _hit(2)])]
    diagnosis = diagnose_report(_report(records), questions={"q1": _golden(("a.txt",))})
    question = diagnosis.questions[0]
    assert question.recalled_documents == ()
    assert question.doc_missed_all is True


def test_doc_missed_all_false_without_dataset():
    """没传数据集时不得声称「文档没进池」（那是无从判断的）。"""
    diagnosis = diagnose_report(_report([_record("q1", hits=[_hit(1)])]))
    assert diagnosis.questions[0].expected_documents == ()
    assert diagnosis.questions[0].doc_missed_all is False


# ---- 渲染 ----


def test_render_includes_advice_and_question_ids():
    records = [_record("low-1", hits=[_hit(6, matched=["e"])])]
    text = render_diagnosis(diagnose_report(_report(records), source="unit"), limit=5)
    assert "召回但排后" in text
    assert Cause.RERANKABLE.value in text
    assert "low-1" in text
    assert "RAG_RERANK_ENABLED" in text


def test_render_reports_all_ok_without_failures():
    text = render_diagnosis(diagnose_report(_report([_record(hits=[_hit(1, matched=["e"])])])))
    assert "命中" in text
    assert "可操作性归因" not in text


def test_render_shows_expected_documents_and_truncation():
    records = [_record("big", hits=[_hit(i) for i in range(1, 11)], hit_count=25)]
    diagnosis = diagnose_report(_report(records), questions={"big": _golden(("a.txt",))})
    text = render_diagnosis(diagnosis)
    assert "期望文档" in text
    assert "明细截断" in text


def test_render_places_advisories_before_breakdown():
    diag = diagnose_report(_report([_record("ana-1", "anaphora", hits=[])]), source="unit")
    text = render_diagnosis(diag)
    assert "配置层前置提示" in text
    assert text.index("配置层前置提示") < text.index("失败分布")


def test_cause_order_covers_every_cause():
    assert set(CAUSE_ORDER) == {cause.value for cause in Cause}


# ---- 配置层前置提示（advisories）----


def _codes(diagnosis):
    return {item.code for item in diagnosis.advisories()}


def test_advisory_rewrite_off_with_anaphora():
    """纯指代题失败 + 改写关闭 → 必须先提示开改写（否则会误判成阈值/召回问题）。"""
    records = [_record("ana-1", "anaphora", hits=[])]
    diag = diagnose_report(_report(records, config={"rag_query_rewrite_enabled": False}))
    assert "rewrite_off_with_anaphora" in _codes(diag)


def test_advisory_silent_when_rewrite_on():
    records = [_record("ana-1", "anaphora", hits=[])]
    diag = diagnose_report(_report(records, config={"rag_query_rewrite_enabled": True}))
    assert "rewrite_off_with_anaphora" not in _codes(diag)


def test_advisory_rerank_off_with_ranked_low():
    records = [_record("pn-1", hits=[_hit(6, matched=["e"])])]
    diag = diagnose_report(_report(records, config={"rag_rerank_enabled": False, "rag_top_k": 4}))
    assert "rerank_off_with_ranked_low" in _codes(diag)


def test_advisory_silent_when_rerank_on():
    records = [_record("pn-1", hits=[_hit(6, matched=["e"])])]
    diag = diagnose_report(_report(records, config={"rag_rerank_enabled": True, "rag_top_k": 4}))
    assert "rerank_off_with_ranked_low" not in _codes(diag)


def test_advisory_target_doc_not_recalled_requires_dataset():
    records = [_record("q1", hits=[_hit(1), _hit(2)])]
    assert "target_doc_not_recalled" not in _codes(diagnose_report(_report(records)))

    with_dataset = diagnose_report(_report(records), questions={"q1": _golden(("a.txt",))})
    assert "target_doc_not_recalled" in _codes(with_dataset)


def test_advisory_threshold_only_when_enabled():
    records = [_record("q1", hits=[_hit(1)])]
    on = diagnose_report(_report(records, config={"rag_score_threshold": 0.3}))
    assert "threshold_on_with_unfilled_pool" in _codes(on)

    off = diagnose_report(_report(records, config={"rag_score_threshold": 0.0}))
    assert "threshold_on_with_unfilled_pool" not in _codes(off)


def test_advisory_target_doc_excludes_anaphora_when_rewrite_off():
    """改写关闭时纯指代题的零候选是预期行为，不该报成「文档没进池」（会误导成索引问题）。"""
    records = [_record("ana-1", "anaphora", hits=[])]
    diag = diagnose_report(
        _report(records, config={"rag_query_rewrite_enabled": False}),
        questions={"ana-1": _golden(("a.txt",))},
    )
    assert "rewrite_off_with_anaphora" in _codes(diag)
    assert "target_doc_not_recalled" not in _codes(diag)


def test_advisory_target_doc_still_reports_non_anaphora():
    records = [_record("fact-1", "simple_fact", hits=[_hit(1), _hit(2)])]
    diag = diagnose_report(_report(records), questions={"fact-1": _golden(("a.txt",))})
    assert "target_doc_not_recalled" in _codes(diag)
