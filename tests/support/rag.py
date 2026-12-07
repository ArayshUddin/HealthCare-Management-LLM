"""Test doubles and helpers for RAG tests. MOCK: not for production use."""

from __future__ import annotations

import hashlib
import math
import uuid
from pathlib import Path

from app.ai.rag.ingestion import IngestionService
from app.ai.rag.memory_store import InMemoryKnowledgeBase
from app.ai.rag.schemas import DocumentRecord
from app.ai.rag.sources import LocalDirectorySource
from app.ai.rag.text import keyword_terms

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "clinic_docs"
TEXT_FIXTURES = [
    "clinic_overview.pdf",
    "services_and_fees.pdf",
    "doctors_directory.pdf",
    "appointment_policies.pdf",
    "faq_multilingual.pdf",
    "parking_and_facilities.pdf",
]


class HashingEmbedder:
    """MOCK embedder: deterministic bag-of-words feature hashing.

    Cosine similarity approximates term overlap, which is enough to test
    plumbing, fusion and gating without calling a real embedding API.
    """

    model = "mock-hashing-embedder"

    def __init__(self, dimensions: int = 4096) -> None:  # large: avoids hash collisions
        self.dimensions = dimensions
        self.document_calls = 0
        self.query_calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for term in keyword_terms(text):
            bucket = int(hashlib.sha256(term.encode()).hexdigest(), 16) % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vector(text)


def fixture_record(filename: str, *, status: str = "pending") -> DocumentRecord:
    data = (FIXTURES / filename).read_bytes()
    return DocumentRecord(
        id=uuid.uuid4(),
        name=filename.replace("_", " ").replace(".pdf", "") + ".pdf",
        sha256=hashlib.sha256(data).hexdigest(),
        storage_path=filename,
        status=status,
    )


async def ingest_fixtures(
    filenames: list[str] = TEXT_FIXTURES,
) -> tuple[InMemoryKnowledgeBase, HashingEmbedder, dict[str, DocumentRecord]]:
    kb = InMemoryKnowledgeBase()
    embedder = HashingEmbedder()
    service = IngestionService(
        kb, kb, LocalDirectorySource(FIXTURES), embedder, chunk_max_chars=1200, chunk_min_chars=250
    )
    records = {}
    for filename in filenames:
        record = fixture_record(filename)
        kb.add_document(record)
        result = await service.ingest(record.id)
        assert result.status == "indexed", (filename, result.error)
        records[filename] = record
    return kb, embedder, records
