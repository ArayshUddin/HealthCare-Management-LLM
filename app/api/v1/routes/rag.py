"""Admin-only RAG endpoints: retrieval debugging and document (re)indexing.

Responses include internal retrieval scores, so they are restricted to clinic
administrators and must never be shown to patients.
"""

from __future__ import annotations

import logging
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.ai.llm.errors import LLMProviderError
from app.ai.llm.providers.base import ChatMessage
from app.ai.rag.factory import RAGComponents
from app.ai.rag.ingestion import DocumentNotFoundError
from app.ai.rag.schemas import IngestionResult, RetrievalResult
from app.api.deps import get_rag, require_staff_role
from app.core.auth import StaffMember

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai", tags=["AI knowledge base (admin)"])
require_admin = require_staff_role("admin")


class HistoryMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=2000)


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=10)


def _unavailable(what: str) -> HTTPException:
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"{what} is temporarily unavailable.")


@router.post("/rag/query", response_model=RetrievalResult)
async def debug_rag_query(
    body: RAGQueryRequest,
    _: StaffMember = Depends(require_admin),
    rag: RAGComponents = Depends(get_rag),
) -> RetrievalResult:
    """Run the full retrieval pipeline and return chunks plus debug scores."""
    history = [ChatMessage(role=m.role, content=m.content) for m in body.history]
    try:
        return await rag.search.search(body.query, history)
    except LLMProviderError as exc:
        logger.warning("RAG query failed: embedding provider %s", exc.category)
        raise _unavailable("The embedding service") from exc
    except psycopg.Error as exc:
        logger.warning("RAG query failed: database error %s", type(exc).__name__)
        raise _unavailable("The knowledge base") from exc


@router.post("/knowledge/documents/{document_id}/ingest", response_model=IngestionResult)
async def ingest_document(
    document_id: UUID,
    force: bool = Query(default=False, description="Re-index even if already indexed."),
    _: StaffMember = Depends(require_admin),
    rag: RAGComponents = Depends(get_rag),
) -> IngestionResult:
    """Index one document from Storage. Status and errors are written to the
    ``documents`` row, so a failed or interrupted run can simply be retried."""
    if rag.ingestion is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Document storage is not configured.")
    try:
        return await rag.ingestion.ingest(document_id, force=force)
    except DocumentNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.") from exc
    except psycopg.Error as exc:
        logger.warning("Ingestion failed: database error %s", type(exc).__name__)
        raise _unavailable("The knowledge base") from exc
