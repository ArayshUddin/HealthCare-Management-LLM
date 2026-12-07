from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

BlockKind = Literal["heading", "paragraph", "table"]
DocumentStatus = Literal["pending", "processing", "indexed", "failed"]

NO_RELEVANT_INFORMATION = "NO_RELEVANT_INFORMATION"


class ParsedBlock(BaseModel):
    kind: BlockKind
    text: str
    page: int = Field(ge=1)
    level: int = Field(default=0, ge=0)  # heading level, 1 = largest


class ParsedDocument(BaseModel):
    page_count: int
    blocks: list[ParsedBlock]
    removed_hidden_spans: int = 0
    removed_repeated_lines: int = 0


class Chunk(BaseModel):
    chunk_index: int = Field(ge=0)
    heading: str | None
    content: str = Field(min_length=1)
    page_start: int
    page_end: int
    token_count: int
    content_sha256: str


class StoredChunk(Chunk):
    embedding: list[float]
    embedding_model: str
    metadata: dict = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    id: UUID
    name: str
    sha256: str
    storage_path: str
    status: DocumentStatus


class SearchCandidate(BaseModel):
    """One chunk returned by a single search method."""

    chunk_id: UUID
    document_id: UUID
    document_name: str
    heading: str | None
    content: str
    page_start: int | None
    page_end: int | None
    score: float


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_name: str
    heading: str | None
    content: str
    page_start: int | None
    page_end: int | None
    similarity: float | None
    keyword_rank: int | None
    semantic_rank: int | None
    rrf_score: float
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    query: str
    status: Literal["ok", "NO_RELEVANT_INFORMATION"]
    chunks: list[RetrievedChunk]
    # Debug data for authorised admin views only; never shown to patients.
    debug: dict = Field(default_factory=dict)


class IngestionResult(BaseModel):
    document_id: UUID
    status: DocumentStatus
    chunk_count: int = 0
    skipped: bool = False
    error: str | None = None
