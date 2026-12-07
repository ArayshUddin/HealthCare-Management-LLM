import asyncio
import uuid

from app.ai.rag.retrieval import HybridRetriever
from app.ai.rag.schemas import NO_RELEVANT_INFORMATION, SearchCandidate
from tests.support.rag import HashingEmbedder


class ScriptedReranker:
    """MOCK reranker: scores passages by a keyword -> score table."""

    def __init__(self, table: dict[str, float] | None = None, fail: bool = False) -> None:
        self.table = table or {}
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    async def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, passages))
        if self.fail:
            raise RuntimeError("model failed to load")
        return [max((s for k, s in self.table.items() if k in p), default=0.0) for p in passages]


class _StubStore:
    def __init__(self, candidates: list[SearchCandidate]) -> None:
        self.candidates = candidates

    async def semantic_search(self, vector, *, embedding_model, limit):
        return self.candidates[:limit]

    async def keyword_search(self, terms, *, limit):
        return []


def _candidate(text: str, similarity: float) -> SearchCandidate:
    return SearchCandidate(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, text), document_id=uuid.uuid4(),
        document_name="doc.pdf", heading="Heading", content=text,
        page_start=1, page_end=1, score=similarity,
    )


STORE = _StubStore([
    _candidate("opening hours table", 0.70),
    _candidate("cardiology fee table", 0.64),
    _candidate("parking information", 0.60),
    _candidate("very weak match", 0.30),
])


def _retrieve(reranker, query: str = "cardiology fee", **kwargs):
    retriever = HybridRetriever(STORE, HashingEmbedder(), reranker=reranker, min_similarity=0.62, **kwargs)
    return asyncio.run(retriever.retrieve(query))


def test_rerank_gate_orders_by_rerank_score_and_drops_low_scores() -> None:
    reranker = ScriptedReranker({"cardiology": 0.95, "opening": 0.01, "parking": 0.30})
    result = _retrieve(reranker, rerank_bypass_similarity=0.75)
    assert [c.content for c in result.chunks] == ["cardiology fee table", "parking information"]
    assert result.chunks[0].rerank_score == 0.95
    assert result.debug["gate"] == "rerank"


def test_rerank_gate_rejects_moderate_similarity_chunks_the_reranker_rejects() -> None:
    # 0.64-0.70 similarity passes the old cosine gate (0.62) but not the bypass (0.75 here).
    result = _retrieve(ScriptedReranker({}), rerank_bypass_similarity=0.75)
    assert result.status == NO_RELEVANT_INFORMATION


def test_strong_similarity_bypasses_a_literal_reranker() -> None:
    # Regression from real clinic data: "opening hours" vs a "Visiting hours" passage
    # reranked ~0.001 while similarity was 0.70.
    result = _retrieve(ScriptedReranker({"cardiology": 0.9}), rerank_bypass_similarity=0.70)
    assert [c.content for c in result.chunks] == ["cardiology fee table", "opening hours table"]


def test_prefilter_and_candidate_limit_bound_reranker_work() -> None:
    reranker = ScriptedReranker({"weak": 0.99})
    result = _retrieve(reranker, rerank_candidates=2)
    _, passages = reranker.calls[0]
    assert len(passages) == 2  # capped
    assert not any("very weak match" in p for p in passages)  # below 0.50 prefilter
    assert all("very weak" not in c.content for c in result.chunks)


def test_reranker_failure_falls_back_to_similarity_gate() -> None:
    result = _retrieve(ScriptedReranker(fail=True))
    assert result.debug["gate"] == "similarity (reranker failed)"
    assert [c.content for c in result.chunks] == ["opening hours table", "cardiology fee table"]


def test_arabic_script_query_skips_english_reranker() -> None:
    reranker = ScriptedReranker({"cardiology": 0.99})
    result = _retrieve(reranker, query="کارڈیالوجی فیس")
    assert reranker.calls == []
    assert result.debug["gate"] == "similarity"


def test_reranker_sees_heading_with_content() -> None:
    reranker = ScriptedReranker()
    _retrieve(reranker)
    assert reranker.calls[0][1][0].startswith("Heading\n")
