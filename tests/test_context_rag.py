"""RAG 命中裁剪：最终 context Token、metadata 与 sources 同源。"""

from app.modules.ai.chat.context.estimator import default_token_counter
from app.modules.ai.chat.context.rag import fit_hits


def _hit(content: str, *, name: str = "doc", hit_id: str = "c1") -> dict:
    return {
        "chunk_id": hit_id,
        "document_id": "d1",
        "document_name": name,
        "file_id": "f1",
        "knowledge_base_id": "kb1",
        "knowledge_base_name": "KB",
        "seq_no": 1,
        "content": content,
        "score": 0.9,
    }


def test_none_budget_keeps_all_hits() -> None:
    result = fit_hits(
        [_hit("a", hit_id="c1"), _hit("b", hit_id="c2")],
        max_tokens=None,
        start=0,
    )

    assert [hit["chunk_id"] for hit in result.hits] == ["c1", "c2"]
    assert result.truncated is False
    assert result.sources[0]["index"] == 1
    assert result.sources[1]["index"] == 2


def test_zero_budget_returns_empty() -> None:
    result = fit_hits([_hit("a")], max_tokens=0, start=0)

    assert result.hits == []
    assert result.context == ""
    assert result.sources == []
    assert result.truncated is True


def test_final_context_respects_token_budget_and_truncates_content() -> None:
    counter = default_token_counter()
    result = fit_hits([_hit("x" * 1000)], max_tokens=40, start=0)

    assert result.hits
    assert counter.count_text(result.context) <= 40
    assert result.tokens == counter.count_text(result.context)
    assert result.truncated is True
    assert result.hits[0]["document_name"] == "doc"
    assert result.hits[0]["chunk_id"] == "c1"
    assert result.sources[0]["content"] == result.hits[0]["content"][:200]


def test_huge_metadata_is_dropped_not_truncated() -> None:
    result = fit_hits(
        [_hit("content", name="d" * 10000)],
        max_tokens=20,
        start=0,
    )

    assert result.hits == []
    assert result.sources == []
    assert result.truncated is True


def test_tail_hits_are_dropped_and_start_offset_is_preserved() -> None:
    result = fit_hits(
        [_hit("a" * 200, hit_id="c1"), _hit("b" * 200, hit_id="c2")],
        max_tokens=60,
        start=5,
    )

    assert [hit["chunk_id"] for hit in result.hits] == ["c1"]
    assert result.sources[0]["index"] == 6
    assert result.context.startswith("[6]")


def test_sources_come_from_the_same_kept_hit_data() -> None:
    result = fit_hits([_hit("x" * 1000)], max_tokens=40, start=0)

    assert result.sources[0]["content"] == result.hits[0]["content"][:200]
    assert result.sources[0]["document_id"] == result.hits[0]["document_id"]
