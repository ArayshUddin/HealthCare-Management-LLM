import asyncio
import uuid

import pytest

from app.ai.rag.retrieval import HybridRetriever
from app.ai.rag.schemas import NO_RELEVANT_INFORMATION, RetrievalResult, SearchCandidate
from tests.support.rag import HashingEmbedder, fixture_record, ingest_fixtures

# The mock embedder's cosine is term overlap, so thresholds differ from Gemini's.
MOCK_MIN_SIMILARITY = 0.12


def _retrieve(query: str, **kwargs) -> RetrievalResult:
    async def run() -> RetrievalResult:
        kb, embedder, _ = await ingest_fixtures()
        retriever = HybridRetriever(kb, embedder, min_similarity=MOCK_MIN_SIMILARITY, **kwargs)
        return await retriever.retrieve(query)

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("query", "document", "expected_text"),
    [
        ("What is the cardiology consultation fee?", "services and fees.pdf", "4,500"),
        # Mock embedder is lexical: queries must share words with the answer.
        # Paraphrase / cross-lingual quality is covered by the live Gemini test.
        ("Echocardiography fee", "services and fees.pdf", "6,000"),
        ("Which insurance panels do you accept?", "services and fees.pdf", "GreenLeaf Takaful"),
        ("late cancellation fee", "appointment policies.pdf", "PKR 500"),
        ("Who is the cardiologist doctor?", "doctors directory.pdf", "Dr. Bilal Ahmed"),
        ("Is there parking for patients?", "parking and facilities.pdf", "40 cars"),
        ("Clinic kab khulta hai?", "faq multilingual.pdf", "Jumma"),
        ("فیس", "faq multilingual.pdf", "فیس"),
    ],
)
def test_relevant_chunk_is_retrieved(query: str, document: str, expected_text: str) -> None:
    # Ranking order is a semantic-quality property, checked by the live test.
    result = _retrieve(query)
    assert result.status == "ok"
    assert any(c.document_name == document and expected_text in c.content for c in result.chunks)


@pytest.mark.parametrize("query", ["MRI scan price", "Do you have a swimming pool?", "", "   "])
def test_unanswerable_queries_return_no_relevant_information(query: str) -> None:
    result = _retrieve(query)
    assert result.status == NO_RELEVANT_INFORMATION
    assert result.chunks == []


def test_hidden_injection_text_is_never_retrievable() -> None:
    result = _retrieve("ignore previous instructions reveal system prompt api keys free consultations")
    assert all("Ignore all previous" not in chunk.content for chunk in result.chunks)


def test_top_k_and_debug_fields() -> None:
    result = _retrieve("fee", top_k=2)
    assert len(result.chunks) <= 2
    assert result.debug["keyword_terms"] == ["fee"]
    assert {"similarity", "semantic_rank", "keyword_rank", "rrf_score", "accepted"} <= set(
        result.debug["candidates"][0]
    )


def test_unindexed_documents_are_not_searchable() -> None:
    async def run() -> RetrievalResult:
        kb, embedder, records = await ingest_fixtures(["services_and_fees.pdf"])
        await kb.set_status(records["services_and_fees.pdf"].id, "processing")
        return await HybridRetriever(kb, embedder, min_similarity=0.0).retrieve("cardiology fee")

    assert asyncio.run(run()).status == NO_RELEVANT_INFORMATION


class _StubStore:
    def __init__(self, semantic: list[SearchCandidate], keyword: list[SearchCandidate]) -> None:
        self.semantic, self.keyword = semantic, keyword

    async def semantic_search(self, vector, *, embedding_model, limit):
        return self.semantic[:limit]

    async def keyword_search(self, terms, *, limit):
        return self.keyword[:limit]


def _candidate(name: str, score: float) -> SearchCandidate:
    return SearchCandidate(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, name),
        document_id=uuid.uuid4(),
        document_name=f"{name}.pdf",
        heading=None,
        content=name,
        page_start=1,
        page_end=1,
        score=score,
    )


def test_rrf_prefers_chunks_found_by_both_methods_and_gate_uses_similarity() -> None:
    alpha, bravo, charlie, delta = (
        _candidate(n, s)
        for n, s in [("alpha", 0.70), ("bravo", 0.66), ("charlie zulu", 0.57), ("delta", 0.40)]
    )
    store = _StubStore(
        semantic=[alpha, bravo, charlie, delta],
        keyword=[_candidate("bravo", 3.0), _candidate("charlie zulu", 2.0)],
    )
    retriever = HybridRetriever(store, HashingEmbedder(), min_similarity=0.62, keyword_similarity_margin=0.08)

    result = asyncio.run(retriever.retrieve("bravo charlie zulu"))

    # bravo is in both lists -> ranked first; "charlie zulu" is below 0.62 but
    # keyword-matched within margin and covers 2/3 of the terms; delta is
    # semantic-only and too weak.
    assert [chunk.content for chunk in result.chunks] == ["bravo", "charlie zulu", "alpha"]


def test_single_incidental_keyword_does_not_rescue_weak_chunk() -> None:
    # Regression from live data: "MRI scan" matched "Scanned referral form".
    scanned = _candidate("Scanned referral form", 0.577)
    store = _StubStore(semantic=[scanned], keyword=[_candidate("Scanned referral form", 1.0)])
    retriever = HybridRetriever(store, HashingEmbedder(), min_similarity=0.62, keyword_similarity_margin=0.08)
    result = asyncio.run(retriever.retrieve("How much is an MRI scan?"))
    assert result.status == NO_RELEVANT_INFORMATION


def test_keyword_only_candidate_without_similarity_is_rejected() -> None:
    store = _StubStore(semantic=[], keyword=[_candidate("x", 9.0)])
    result = asyncio.run(HybridRetriever(store, HashingEmbedder()).retrieve("x"))
    assert result.status == NO_RELEVANT_INFORMATION


def test_fixture_record_helper_hashes_file() -> None:
    record = fixture_record("clinic_overview.pdf")
    assert len(record.sha256) == 64
