"""Builds the RAG stack from settings, so the API, scripts and live tests wire
it identically."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from psycopg_pool import ConnectionPool

from app.ai.llm.manager import LLMProviderManager
from app.ai.rag.embeddings import GeminiEmbedder, create_embedder
from app.ai.rag.ingestion import IngestionService
from app.ai.rag.pg_store import PostgresKnowledgeBase
from app.ai.rag.pipeline import RAGSearchService
from app.ai.rag.rerank import FlashRankReranker, Reranker
from app.ai.rag.retrieval import HybridRetriever
from app.ai.rag.rewrite import QueryRewriter
from app.ai.rag.sources import SupabaseStorageSource
from app.ai.rag.store import DocumentRepository, KnowledgeStore
from app.core.config import Settings


def create_reranker(settings: Settings) -> Reranker | None:
    if settings.rag_reranker == "none":
        return None
    return FlashRankReranker(
        settings.rag_reranker_model,
        cache_dir=Path(settings.rag_reranker_cache_dir),
        max_length=settings.rag_reranker_max_length,
    )


def create_retriever(
    settings: Settings, store: KnowledgeStore, embedder, *, reranker: Reranker | None
) -> HybridRetriever:
    return HybridRetriever(
        store,
        embedder,
        candidate_pool=settings.rag_candidate_pool,
        top_k=settings.rag_top_k,
        rrf_k=settings.rag_rrf_k,
        min_similarity=settings.rag_min_similarity,
        keyword_similarity_margin=settings.rag_keyword_similarity_margin,
        keyword_min_coverage=settings.rag_keyword_min_coverage,
        reranker=reranker,
        rerank_candidates=settings.rag_rerank_candidates,
        rerank_min_score=settings.rag_rerank_min_score,
        rerank_prefilter_similarity=settings.rag_rerank_prefilter_similarity,
        rerank_bypass_similarity=settings.rag_rerank_bypass_similarity,
    )


def create_search_service(
    settings: Settings,
    retriever: HybridRetriever,
    llm: LLMProviderManager | None,
) -> RAGSearchService:
    rewriter = QueryRewriter(llm) if llm is not None and settings.rag_query_rewrite_enabled else None
    return RAGSearchService(
        retriever,
        rewriter,
        confident_similarity=settings.rag_rewrite_below_similarity,
        rewritten_min_similarity=settings.rag_rewritten_min_similarity,
    )


@dataclass
class RAGComponents:
    """Long-lived RAG objects owned by the FastAPI app (see app.main)."""

    pool: ConnectionPool
    knowledge_base: PostgresKnowledgeBase
    embedder: GeminiEmbedder
    reranker: Reranker | None
    search: RAGSearchService
    ingestion: IngestionService | None
    storage: SupabaseStorageSource | None

    @property
    def documents(self) -> DocumentRepository:
        return self.knowledge_base

    async def aclose(self) -> None:
        """Closes owned clients. The pool is owned by the app, not by RAG."""
        await self.embedder.aclose()
        if self.storage is not None:
            await self.storage.aclose()


def create_db_pool(settings: Settings) -> ConnectionPool | None:
    db_url = settings.supabase_db_url.get_secret_value()
    if not db_url:
        return None
    # Connects in the background; requests wait for a connection if needed.
    return ConnectionPool(db_url, min_size=1, max_size=5, open=True, kwargs={"connect_timeout": 15})


def create_rag_components(
    settings: Settings, llm: LLMProviderManager | None, pool: ConnectionPool | None
) -> RAGComponents | None:
    """None when the database or embedding keys are not configured."""
    embedder = create_embedder(settings)
    if pool is None or embedder is None:
        return None

    knowledge_base = PostgresKnowledgeBase(pool.connection)
    reranker = create_reranker(settings)
    retriever = create_retriever(settings, knowledge_base, embedder, reranker=reranker)

    storage = None
    ingestion = None
    secret = settings.supabase_secret_key.get_secret_value()
    if settings.supabase_url and secret:
        storage = SupabaseStorageSource(settings.supabase_url, secret, settings.supabase_knowledge_bucket)
        ingestion = IngestionService(
            knowledge_base,
            knowledge_base,
            storage,
            embedder,
            chunk_max_chars=settings.rag_chunk_max_chars,
            chunk_min_chars=settings.rag_chunk_min_chars,
        )
    return RAGComponents(
        pool=pool,
        knowledge_base=knowledge_base,
        embedder=embedder,
        reranker=reranker,
        search=create_search_service(settings, retriever, llm),
        ingestion=ingestion,
        storage=storage,
    )
