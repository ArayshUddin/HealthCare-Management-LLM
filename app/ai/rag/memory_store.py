"""In-memory document repository + knowledge store, for tests and local runs.

Not for production: contents are lost on restart.
"""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from uuid import UUID

from app.ai.rag.schemas import DocumentRecord, DocumentStatus, SearchCandidate, StoredChunk
from app.ai.rag.text import normalize_text

_TOKEN = re.compile(r"\w+", re.UNICODE)


@dataclass
class _Row:
    id: UUID
    document_id: UUID
    chunk: StoredChunk
    tokens: list[str]


class InMemoryKnowledgeBase:
    def __init__(self) -> None:
        self._documents: dict[UUID, DocumentRecord] = {}
        self._errors: dict[UUID, str | None] = {}
        self._rows: dict[UUID, list[_Row]] = {}
        self._lock = asyncio.Lock()

    # --- DocumentRepository ------------------------------------------------
    def add_document(self, record: DocumentRecord) -> None:
        self._documents[record.id] = record

    def error_of(self, document_id: UUID) -> str | None:
        return self._errors.get(document_id)

    async def get(self, document_id: UUID) -> DocumentRecord | None:
        return self._documents.get(document_id)

    async def set_status(
        self, document_id: UUID, status: DocumentStatus, error: str | None = None
    ) -> None:
        record = self._documents[document_id]
        self._documents[document_id] = record.model_copy(update={"status": status})
        self._errors[document_id] = error

    async def list_by_status(self, status: DocumentStatus) -> list[DocumentRecord]:
        return [d for d in self._documents.values() if d.status == status]

    # --- KnowledgeStore ----------------------------------------------------
    async def replace_chunks(self, document_id: UUID, chunks: list[StoredChunk]) -> None:
        rows = [
            _Row(
                id=uuid.uuid4(),
                document_id=document_id,
                chunk=chunk,
                tokens=_TOKEN.findall(normalize_text(f"{chunk.heading or ''} {chunk.content}").lower()),
            )
            for chunk in chunks
        ]
        async with self._lock:
            self._rows[document_id] = rows

    async def count_chunks(self, document_id: UUID) -> int:
        return len(self._rows.get(document_id, []))

    async def semantic_search(
        self, vector: list[float], *, embedding_model: str, limit: int
    ) -> list[SearchCandidate]:
        scored = [
            (sum(a * b for a, b in zip(vector, row.chunk.embedding)), row)
            for row in self._searchable()
            if row.chunk.embedding_model == embedding_model
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._candidate(row, score) for score, row in scored[:limit]]

    async def keyword_search(self, terms: list[str], *, limit: int) -> list[SearchCandidate]:
        rows = self._searchable()
        if not rows or not terms:
            return []
        # BM25 with prefix matching (mirrors Postgres "term:*" queries).
        avg_len = sum(len(r.tokens) for r in rows) / len(rows)
        df = {t: sum(any(tok.startswith(t) for tok in r.tokens) for r in rows) for t in terms}
        scored = []
        for row in rows:
            counts = Counter(row.tokens)
            score = 0.0
            for term in terms:
                tf = sum(c for tok, c in counts.items() if tok.startswith(term))
                if not tf:
                    continue
                idf = math.log(1 + (len(rows) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(row.tokens) / avg_len))
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._candidate(row, score) for score, row in scored[:limit]]

    def _searchable(self) -> list[_Row]:
        return [
            row
            for document_id, rows in self._rows.items()
            if self._documents.get(document_id) and self._documents[document_id].status == "indexed"
            for row in rows
            if not row.chunk.metadata.get("injection_suspected")
        ]

    def _candidate(self, row: _Row, score: float) -> SearchCandidate:
        return SearchCandidate(
            chunk_id=row.id,
            document_id=row.document_id,
            document_name=self._documents[row.document_id].name,
            heading=row.chunk.heading,
            content=row.chunk.content,
            page_start=row.chunk.page_start,
            page_end=row.chunk.page_end,
            score=score,
        )
