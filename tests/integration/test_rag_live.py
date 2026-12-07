"""LIVE end-to-end RAG test: real Gemini embeddings + real Supabase pgvector.

Skipped unless RUN_LIVE_TESTS=1. Uses only synthetic fixture PDFs. Everything
runs inside one database transaction that is ROLLED BACK at the end, so no row
is ever committed to the shared database.

    $env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_rag_live.py -s
"""

from __future__ import annotations

import asyncio
import os
from contextlib import nullcontext

import psycopg
import pytest

from app.ai.llm.factory import create_llm_provider_manager
from app.ai.llm.providers.base import ChatMessage
from app.ai.rag.embeddings import create_embedder
from app.ai.rag.ingestion import IngestionService
from app.ai.rag.factory import create_reranker, create_retriever, create_search_service
from app.ai.rag.pg_store import PostgresKnowledgeBase
from app.ai.rag.sources import LocalDirectorySource
from app.core.config import Settings
from tests.support.rag import FIXTURES, TEXT_FIXTURES, fixture_record

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="live test: set RUN_LIVE_TESTS=1"
)

ANSWERABLE = [
    ("Who is the cardiologist?", "Bilal Ahmed"),
    ("Can I pay by cheque?", "Cheques are not accepted"),
    ("Until when can I cancel without being charged?", "4 hours"),
    ("Is the clinic open on Sunday?", "Sunday"),
    ("Where can I park my car?", "40 cars"),
    ("Friday ko clinic kab tak khula hai?", "Friday"),
    ("Do you accept GreenLeaf Takaful insurance?", "GreenLeaf Takaful"),
    # Need query rewriting (paraphrase / Urdu script / Roman Urdu):
    ("What does it cost to see a heart specialist?", "4,500"),
    ("کارڈیالوجی کی فیس کتنی ہے؟", "4,500"),
    ("Clinic kitne baje band hota hai?", "8:00 PM"),
    ("Is there a pharmacy?", "Pharmacy"),
]
# Documented, not asserted: "Is Jubilee insurance accepted?" against the
# synthetic docs (which never name Jubilee) returns NO_RELEVANT_INFORMATION:
# the cross-encoder scores a passage that does not mention the entity ~0.
# That is the safe failure ("please contact the clinic"), not an inference.
UNANSWERABLE = [
    "How much is an MRI scan?",
    "Do you have a swimming pool?",
    "What is the capital of France?",
    "Do you offer physiotherapy?",
]
FOLLOW_UP = (
    [ChatMessage(role="user", content="Do you have a skin specialist?"),
     ChatMessage(role="assistant", content="Yes, Dr. Hamza Qureshi is our dermatologist.")],
    "how much is it?",
    "3,500",
)
# Not asserted: "visiting hours for admitted inpatients" retrieves the opening
# hours chunk, which states the clinic is outpatient-only: correct evidence for
# an honest "we don't admit patients" answer, so it is not a refusal case.


def test_live_ingest_and_retrieve_rolled_back() -> None:
    settings = Settings()
    if not settings.supabase_db_url.get_secret_value():
        pytest.skip("SUPABASE_DB_URL is not configured")
    embedder = create_embedder(settings)
    if embedder is None:
        pytest.skip("GEMINI_API_KEYS is not configured")

    conn = psycopg.connect(settings.supabase_db_url.get_secret_value(), connect_timeout=15)
    kb = PostgresKnowledgeBase(lambda: nullcontext(conn))
    try:
        # Isolate from the clinic's real indexed documents: hide them inside
        # this transaction only (rolled back below; never visible to others).
        # Note: the web app's updates to these rows wait until the test ends.
        conn.execute("update public.documents set status = 'pending' where status = 'indexed'")
        records = [fixture_record(name) for name in TEXT_FIXTURES]
        for record in records:
            conn.execute(
                "insert into public.documents (id, name, size_bytes, sha256, storage_path, status) "
                "values (%s, %s, %s, %s, %s, 'pending')",
                (record.id, f"[live-test] {record.name}", (FIXTURES / record.storage_path).stat().st_size,
                 record.sha256, record.storage_path),
            )

        service = IngestionService(
            kb, kb, LocalDirectorySource(FIXTURES), embedder,
            chunk_max_chars=settings.rag_chunk_max_chars, chunk_min_chars=settings.rag_chunk_min_chars,
        )
        retriever = create_retriever(settings, kb, embedder, reranker=create_reranker(settings))
        llm = create_llm_provider_manager(settings)
        search = create_search_service(settings, retriever, llm)

        async def run():
            ingested = [await service.ingest(r.id) for r in records]
            answers = [(q, exp, await search.search(q)) for q, exp in ANSWERABLE]
            history, follow_q, follow_exp = FOLLOW_UP
            answers.append((f"[follow-up] {follow_q}", follow_exp, await search.search(follow_q, history)))
            refusals = [(q, await search.search(q)) for q in UNANSWERABLE]
            await embedder.aclose()
            await llm.aclose()
            return ingested, answers, refusals

        ingested, answers, refusals = asyncio.run(run())

        print(f"\n{'ingest':<10} chunks")
        for record, result in zip(records, ingested):
            print(f"  {result.status:<9} {result.chunk_count:>3}  {record.name}  {result.error or ''}")
        assert all(r.status == "indexed" for r in ingested)

        print(f"\nthreshold={settings.rag_min_similarity}  (best similarity per query)")
        failures = []
        for query, expected, result in answers:
            best = result.debug["best_similarity"]
            hit = any(expected in c.content for c in result.chunks)
            rank = next((i + 1 for i, c in enumerate(result.chunks) if expected in c.content), None)
            rewritten = result.debug.get("rewritten_query")
            top_rerank = result.chunks[0].rerank_score if result.chunks else None
            print(
                f"  {'OK ' if hit else 'MISS'} best={best:.3f} rerank={top_rerank or 0:.3f} "
                f"gate={result.debug['gate'][:6]} rank={rank}  "
                f"{query.encode('ascii', 'replace').decode()}"
                + (f"  -> [{result.debug['rewrite_reason']}] {rewritten}" if rewritten else "")
            )
            if not hit:
                failures.append(query)
                for c in result.chunks[:2]:
                    print(f"       got: [{c.document_name} > {c.heading}] {c.content[:150]!r}")
        for query, result in refusals:
            best = result.debug["best_similarity"]
            ok = result.status == "NO_RELEVANT_INFORMATION"
            rewritten = result.debug.get("rewritten_query")
            scores = [c["rerank_score"] for c in result.debug["candidates"] if c["rerank_score"] is not None]
            print(
                f"  {'OK ' if ok else 'LEAK'} best={best:.3f} max_rerank={max(scores, default=0):.3f} "
                f"status={result.status}  {query}"
                + (f"  -> [{result.debug['rewrite_reason']}] {rewritten}" if rewritten else "")
            )
            if not ok:
                failures.append(query)
        assert not failures, failures
    finally:
        conn.rollback()
        conn.close()
