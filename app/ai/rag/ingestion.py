"""Document ingestion: fetch -> verify hash -> parse -> chunk -> embed -> store.

Status lifecycle on ``documents``: pending -> processing -> indexed | failed.
Re-running is safe: an indexed document with chunks is skipped unless forced,
and chunks are replaced atomically.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import PurePath
from uuid import UUID

from app.ai.llm.errors import LLMProviderError
from app.ai.rag.chunker import chunk_document
from app.ai.rag.embeddings import Embedder
from app.ai.rag.injection import looks_like_injection
from app.ai.rag.parser import DocumentParseError, parse_pdf
from app.ai.rag.schemas import Chunk, IngestionResult, StoredChunk
from app.ai.rag.sources import DocumentSource, DocumentSourceError
from app.ai.rag.store import DocumentRepository, KnowledgeStore

logger = logging.getLogger(__name__)


class DocumentNotFoundError(LookupError):
    pass


def embedding_text(document_name: str, chunk: Chunk) -> str:
    """Prefix chunk text with its document title and heading path, which
    measurably improves retrieval for short chunks."""
    title = PurePath(document_name).stem
    heading = f"\n{chunk.heading}" if chunk.heading else ""
    return f"{title}{heading}\n\n{chunk.content}"


class IngestionService:
    def __init__(
        self,
        documents: DocumentRepository,
        store: KnowledgeStore,
        source: DocumentSource,
        embedder: Embedder,
        *,
        chunk_max_chars: int,
        chunk_min_chars: int,
    ) -> None:
        self._documents = documents
        self._store = store
        self._source = source
        self._embedder = embedder
        self._max_chars = chunk_max_chars
        self._min_chars = chunk_min_chars

    async def ingest(self, document_id: UUID, *, force: bool = False) -> IngestionResult:
        document = await self._documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError(str(document_id))

        if document.status == "indexed" and not force:
            existing = await self._store.count_chunks(document_id)
            if existing:
                return IngestionResult(
                    document_id=document_id, status="indexed", chunk_count=existing, skipped=True
                )

        await self._documents.set_status(document_id, "processing")
        try:
            data = await self._source.fetch(document)
            if hashlib.sha256(data).hexdigest() != document.sha256.lower():
                raise DocumentParseError("File content does not match its recorded SHA-256 hash.")
            parsed = await asyncio.to_thread(parse_pdf, data)
            chunks = chunk_document(parsed, max_chars=self._max_chars, min_chars=self._min_chars)
            vectors = await self._embedder.embed_documents(
                [embedding_text(document.name, chunk) for chunk in chunks]
            )
            stored = [
                StoredChunk(
                    **chunk.model_dump(),
                    embedding=vector,
                    embedding_model=self._embedder.model,
                    metadata={"injection_suspected": looks_like_injection(chunk.content)},
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            await self._store.replace_chunks(document_id, stored)
        except (DocumentParseError, DocumentSourceError) as exc:
            return await self._fail(document_id, str(exc))
        except LLMProviderError as exc:
            logger.warning("Embedding failed for document %s: %s", document_id, exc.category)
            return await self._fail(
                document_id, "The embedding service is unavailable. Retry indexing later."
            )
        except Exception:
            logger.exception("Unexpected ingestion failure for document %s", document_id)
            await self._fail(document_id, "Unexpected indexing error. See service logs.")
            raise

        await self._documents.set_status(document_id, "indexed")
        flagged = sum(chunk.metadata["injection_suspected"] for chunk in stored)
        if flagged:
            logger.warning(
                "Document %s: %d chunk(s) flagged as possible prompt injection", document_id, flagged
            )
        return IngestionResult(document_id=document_id, status="indexed", chunk_count=len(stored))

    async def _fail(self, document_id: UUID, message: str) -> IngestionResult:
        await self._documents.set_status(document_id, "failed", message)
        return IngestionResult(document_id=document_id, status="failed", error=message)
