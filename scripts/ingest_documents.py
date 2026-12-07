"""Index clinic documents from Supabase Storage into knowledge_chunks.

Usage:
    python scripts/ingest_documents.py                 # every 'pending' document
    python scripts/ingest_documents.py --retry-failed  # also retry 'failed' ones
    python scripts/ingest_documents.py --id <uuid> [--force]

Requires SUPABASE_DB_URL, SUPABASE_URL, SUPABASE_SECRET_KEY and GEMINI_API_KEYS.
Prints document names and outcomes only; never prints secrets or file contents.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import UUID

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ai.rag.embeddings import create_embedder  # noqa: E402
from app.ai.rag.ingestion import IngestionService  # noqa: E402
from app.ai.rag.pg_store import PostgresKnowledgeBase  # noqa: E402
from app.ai.rag.sources import SupabaseStorageSource  # noqa: E402
from app.core.config import Settings  # noqa: E402


async def main(args: argparse.Namespace) -> int:
    settings = Settings()
    db_url = settings.supabase_db_url.get_secret_value()
    secret_key = settings.supabase_secret_key.get_secret_value()
    missing = [
        name
        for name, value in [
            ("SUPABASE_DB_URL", db_url),
            ("SUPABASE_URL", settings.supabase_url),
            ("SUPABASE_SECRET_KEY", secret_key),
        ]
        if not value
    ]
    embedder = create_embedder(settings)
    if embedder is None:
        missing.append("GEMINI_API_KEYS")
    if missing:
        print("Missing configuration:", ", ".join(missing))
        return 2

    kb = PostgresKnowledgeBase(lambda: psycopg.connect(db_url, connect_timeout=15))
    source = SupabaseStorageSource(settings.supabase_url, secret_key, settings.supabase_knowledge_bucket)
    service = IngestionService(
        kb, kb, source, embedder,
        chunk_max_chars=settings.rag_chunk_max_chars,
        chunk_min_chars=settings.rag_chunk_min_chars,
    )

    try:
        if args.id:
            targets = [UUID(args.id)]
        else:
            documents = await kb.list_by_status("pending")
            if args.retry_failed:
                documents += await kb.list_by_status("failed")
            targets = [doc.id for doc in documents]
            names = {doc.id: doc.name for doc in documents}

        if not targets:
            print("Nothing to index.")
            return 0

        exit_code = 0
        for document_id in targets:
            result = await service.ingest(document_id, force=args.force)
            label = names.get(document_id, str(document_id)) if not args.id else str(document_id)
            detail = "skipped (already indexed)" if result.skipped else (result.error or "")
            print(f"{result.status:<8} {result.chunk_count:>3} chunks  {label}  {detail}")
            if result.status == "failed":
                exit_code = 1
        return exit_code
    finally:
        await source.aclose()
        await embedder.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", help="index a single document by id")
    parser.add_argument("--force", action="store_true", help="re-index even if already indexed")
    parser.add_argument("--retry-failed", action="store_true", help="also retry failed documents")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
