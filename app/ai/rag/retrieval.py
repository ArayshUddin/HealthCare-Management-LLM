"""Hybrid retrieval: semantic + keyword, fused with Reciprocal Rank Fusion,
then a confidence gate that returns NO_RELEVANT_INFORMATION instead of weak
matches.

Gate, preferred: a cross-encoder reranker scores the top fused candidates. A
chunk is accepted when EITHER signal is strong: rerank score >= rerank_min_score,
or cosine similarity >= rerank_bypass_similarity. The small ms-marco rerankers
are literal: on the clinic's real wording they scored "opening hours" vs a
"Visiting hours ... 9:00 AM to 9:00 PM" passage ~0.001 while similarity was
0.70+, and measured leaks never exceeded 0.635 similarity. Reranker-accepted
chunks come first (by rerank score), then similarity-accepted (by similarity).

Gate, fallback (reranker disabled, failing, or non-Latin query): absolute
cosine similarity. A keyword match earns a small similarity allowance when the
chunk contains most of the query terms.
"""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from app.ai.language import ARABIC_SCRIPT
from app.ai.rag.embeddings import Embedder
from app.ai.rag.rerank import Reranker
from app.ai.rag.schemas import (
    NO_RELEVANT_INFORMATION,
    RetrievalResult,
    RetrievedChunk,
    SearchCandidate,
)
from app.ai.rag.store import KnowledgeStore
from app.ai.rag.text import keyword_terms, normalize_text, term_coverage

logger = logging.getLogger(__name__)

# The default reranker is English-only; Arabic-script queries use the fallback gate.
_ARABIC_SCRIPT = ARABIC_SCRIPT


class HybridRetriever:
    def __init__(
        self,
        store: KnowledgeStore,
        embedder: Embedder,
        *,
        candidate_pool: int = 20,
        top_k: int = 4,
        rrf_k: int = 60,
        min_similarity: float = 0.62,
        keyword_similarity_margin: float = 0.08,
        keyword_min_coverage: float = 0.5,
        reranker: Reranker | None = None,
        rerank_candidates: int = 5,
        rerank_min_score: float = 0.02,
        rerank_prefilter_similarity: float = 0.50,
        rerank_bypass_similarity: float = 0.70,
    ) -> None:
        self._rerank_bypass = rerank_bypass_similarity
        self._keyword_min_coverage = keyword_min_coverage
        self._reranker = reranker
        self._rerank_candidates = rerank_candidates
        self._rerank_min_score = rerank_min_score
        self._rerank_prefilter = rerank_prefilter_similarity
        self._store = store
        self._embedder = embedder
        self._candidate_pool = candidate_pool
        self._top_k = top_k
        self._rrf_k = rrf_k
        self._min_similarity = min_similarity
        self._keyword_margin = keyword_similarity_margin

    async def retrieve(
        self, query: str, *, top_k: int | None = None, min_similarity: float | None = None
    ) -> RetrievalResult:
        threshold = self._min_similarity if min_similarity is None else min_similarity
        normalized = normalize_text(query)
        if not normalized:
            return RetrievalResult(query=query, status=NO_RELEVANT_INFORMATION, chunks=[])

        terms = keyword_terms(normalized)
        vector = await self._embedder.embed_query(normalized)
        semantic, keyword = await asyncio.gather(
            self._store.semantic_search(
                vector, embedding_model=self._embedder.model, limit=self._candidate_pool
            ),
            self._store.keyword_search(terms, limit=self._candidate_pool),
        )

        fused = self._fuse(semantic, keyword)
        gate = "similarity"
        accepted: list[RetrievedChunk] | None = None
        if self._reranker is not None and not _ARABIC_SCRIPT.search(normalized):
            accepted, fused = await self._rerank_gate(normalized, fused)
            gate = "rerank" if accepted is not None else "similarity (reranker failed)"
        if accepted is None:
            accepted = [chunk for chunk in fused if self._passes_gate(chunk, terms, threshold)]
        selected = accepted[: top_k or self._top_k]
        accepted_ids = {c.chunk_id for c in accepted}

        debug = {
            "normalized_query": normalized,
            "keyword_terms": terms,
            "semantic_candidates": len(semantic),
            "keyword_candidates": len(keyword),
            "best_similarity": max((c.score for c in semantic), default=None),
            "gate": gate,
            "min_similarity": threshold,
            "rerank_min_score": self._rerank_min_score if gate == "rerank" else None,
            "candidates": [
                {
                    "chunk_id": str(c.chunk_id),
                    "document": c.document_name,
                    "heading": c.heading,
                    "similarity": c.similarity,
                    "semantic_rank": c.semantic_rank,
                    "keyword_rank": c.keyword_rank,
                    "rrf_score": round(c.rrf_score, 5),
                    "rerank_score": c.rerank_score,
                    "accepted": c.chunk_id in accepted_ids,
                }
                for c in fused
            ],
        }
        return RetrievalResult(
            query=query,
            status="ok" if selected else NO_RELEVANT_INFORMATION,
            chunks=selected,
            debug=debug,
        )

    def _fuse(
        self, semantic: list[SearchCandidate], keyword: list[SearchCandidate]
    ) -> list[RetrievedChunk]:
        by_id: dict[UUID, dict] = {}
        for rank, candidate in enumerate(semantic, start=1):
            entry = by_id.setdefault(candidate.chunk_id, {"candidate": candidate, "rrf": 0.0})
            entry["semantic_rank"] = rank
            entry["similarity"] = candidate.score
            entry["rrf"] += 1.0 / (self._rrf_k + rank)
        for rank, candidate in enumerate(keyword, start=1):
            entry = by_id.setdefault(candidate.chunk_id, {"candidate": candidate, "rrf": 0.0})
            entry["keyword_rank"] = rank
            entry["rrf"] += 1.0 / (self._rrf_k + rank)

        fused = [
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=entry["candidate"].document_id,
                document_name=entry["candidate"].document_name,
                heading=entry["candidate"].heading,
                content=entry["candidate"].content,
                page_start=entry["candidate"].page_start,
                page_end=entry["candidate"].page_end,
                similarity=entry.get("similarity"),
                semantic_rank=entry.get("semantic_rank"),
                keyword_rank=entry.get("keyword_rank"),
                rrf_score=entry["rrf"],
            )
            for chunk_id, entry in by_id.items()
        ]
        fused.sort(key=lambda chunk: chunk.rrf_score, reverse=True)
        return fused

    async def _rerank_gate(
        self, query: str, fused: list[RetrievedChunk]
    ) -> tuple[list[RetrievedChunk] | None, list[RetrievedChunk]]:
        """Returns (accepted chunks or None if the reranker failed, fused list
        annotated with rerank scores)."""
        assert self._reranker is not None
        pool = [
            c for c in fused if c.similarity is not None and c.similarity >= self._rerank_prefilter
        ][: self._rerank_candidates]
        if not pool:
            return [], fused
        try:
            scores = await self._reranker.score(
                query, [f"{c.heading or ''}\n{c.content}".strip() for c in pool]
            )
        except Exception:  # model load/inference failure must not break search
            logger.exception("Reranker failed; falling back to similarity gate")
            return None, fused
        scored = {c.chunk_id: s for c, s in zip(pool, scores, strict=True)}
        annotated = [
            c.model_copy(update={"rerank_score": scored[c.chunk_id]}) if c.chunk_id in scored else c
            for c in fused
        ]
        by_rerank = sorted(
            (c for c in annotated if c.rerank_score is not None and c.rerank_score >= self._rerank_min_score),
            key=lambda c: c.rerank_score or 0.0,
            reverse=True,
        )
        rerank_ids = {c.chunk_id for c in by_rerank}
        by_similarity = sorted(
            (
                c for c in annotated
                if c.chunk_id not in rerank_ids and (c.similarity or 0.0) >= self._rerank_bypass
            ),
            key=lambda c: c.similarity or 0.0,
            reverse=True,
        )
        return by_rerank + by_similarity, annotated

    def _passes_gate(self, chunk: RetrievedChunk, terms: list[str], threshold: float) -> bool:
        # A keyword-only hit outside the semantic candidate pool has no known
        # similarity and is treated as not relevant enough.
        if chunk.similarity is None:
            return False
        if chunk.similarity >= threshold:
            return True
        # Keyword rescue for slightly-below-threshold chunks: the chunk must
        # contain MORE than half of the query terms (both terms of a 2-term
        # query), not one incidental word ("MRI scan" vs "Scanned referral form").
        return (
            chunk.keyword_rank is not None
            and chunk.similarity >= threshold - self._keyword_margin
            and term_coverage(terms, f"{chunk.heading or ''} {chunk.content}")
            > self._keyword_min_coverage
        )
