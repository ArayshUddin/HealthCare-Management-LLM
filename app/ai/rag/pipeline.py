"""RAG search entry point used by agents: optional rewrite + hybrid retrieval.

At most one rewrite (one FAST LLM call) per search. Clear questions whose first
search is confident never trigger a rewrite.
"""

from __future__ import annotations

from app.ai.llm.providers.base import ChatMessage
from app.ai.rag.prompts import QUERY_REWRITE_VERSION
from app.ai.rag.retrieval import HybridRetriever
from app.ai.rag.rewrite import QueryRewriter, RewriteReason, upfront_rewrite_reason
from app.ai.rag.schemas import NO_RELEVANT_INFORMATION, RetrievalResult
from app.ai.rag.text import normalize_text


class RAGSearchService:
    def __init__(
        self,
        retriever: HybridRetriever,
        rewriter: QueryRewriter | None = None,
        *,
        confident_similarity: float = 0.68,
        rewritten_min_similarity: float | None = None,
    ) -> None:
        """``rewritten_min_similarity``: stricter gate for rewritten queries.
        Rewrites add generic clinic words ("fee", "for patients") that lift
        similarity to generic chunks, so their matches must score higher."""
        self._retriever = retriever
        self._rewriter = rewriter
        self._confident_similarity = confident_similarity
        self._rewritten_min_similarity = rewritten_min_similarity

    async def search(
        self, query: str, history: list[ChatMessage] | None = None
    ) -> RetrievalResult:
        history = history or []
        reason = upfront_rewrite_reason(query, history) if self._rewriter else None

        if reason is not None:
            rewritten = await self._rewrite(query, history)
            if rewritten:
                result = await self._retrieve_rewritten(rewritten)
                if result.status != NO_RELEVANT_INFORMATION:
                    return self._annotate(result, query, rewritten, reason)
            # Rewrite failed or found nothing: try the original wording once.
            result = await self._retriever.retrieve(query)
            return self._annotate(result, query, rewritten, reason)

        result = await self._retriever.retrieve(query)
        if self._rewriter and normalize_text(query) and not self._is_confident(result):
            rewritten = await self._rewrite(query, history)
            if rewritten and rewritten.lower() != normalize_text(query).lower():
                retry = await self._retrieve_rewritten(rewritten)
                # Prefer the rewritten search when it found evidence; otherwise
                # keep whatever the original wording found.
                chosen = retry if retry.status != NO_RELEVANT_INFORMATION else result
                return self._annotate(chosen, query, rewritten, "uncertain_match")
            return self._annotate(result, query, rewritten, "uncertain_match")
        return self._annotate(result, query, None, None)

    async def _retrieve_rewritten(self, rewritten: str) -> RetrievalResult:
        return await self._retriever.retrieve(rewritten, min_similarity=self._rewritten_min_similarity)

    def _is_confident(self, result: RetrievalResult) -> bool:
        return bool(result.chunks) and (result.chunks[0].similarity or 0.0) >= self._confident_similarity

    async def _rewrite(self, query: str, history: list[ChatMessage]) -> str | None:
        assert self._rewriter is not None
        return await self._rewriter.rewrite(query, history)

    @staticmethod
    def _annotate(
        result: RetrievalResult,
        original: str,
        rewritten: str | None,
        reason: RewriteReason | None,
    ) -> RetrievalResult:
        debug = dict(result.debug)
        debug.update(
            original_query=original,
            rewritten_query=rewritten,
            rewrite_reason=reason,
            rewrite_prompt_version=QUERY_REWRITE_VERSION if reason else None,
        )
        return result.model_copy(update={"query": original, "debug": debug})
