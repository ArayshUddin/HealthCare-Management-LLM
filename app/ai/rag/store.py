"""Storage interfaces for RAG.

``DocumentRepository`` wraps the web app's ``documents`` table (status only).
``KnowledgeStore`` owns ``knowledge_chunks``. Both are implemented in memory
(tests) and in Postgres (``pg_store``).
"""

from typing import Protocol
from uuid import UUID

from app.ai.rag.schemas import DocumentRecord, DocumentStatus, SearchCandidate, StoredChunk


class DocumentRepository(Protocol):
    async def get(self, document_id: UUID) -> DocumentRecord | None: ...

    async def set_status(
        self, document_id: UUID, status: DocumentStatus, error: str | None = None
    ) -> None: ...

    async def list_by_status(self, status: DocumentStatus) -> list[DocumentRecord]: ...


class KnowledgeStore(Protocol):
    async def replace_chunks(self, document_id: UUID, chunks: list[StoredChunk]) -> None:
        """Atomically replace every chunk of a document."""
        ...

    async def count_chunks(self, document_id: UUID) -> int: ...

    async def semantic_search(
        self, vector: list[float], *, embedding_model: str, limit: int
    ) -> list[SearchCandidate]:
        """Indexed documents only; score = cosine similarity."""
        ...

    async def keyword_search(self, terms: list[str], *, limit: int) -> list[SearchCandidate]:
        """Indexed documents only; terms are prefix-matched and OR-ed."""
        ...
