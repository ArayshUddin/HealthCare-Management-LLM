"""Admin-only AI monitoring: providers (key ids and counts, never keys),
circuit breakers, usage per model profile, recent provider errors, database
and schema checks, knowledge base and configuration summary."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.deps import require_staff_role
from app.core.auth import StaffMember
from app.core.config import get_settings
from app.core.health import database_check

router = APIRouter(prefix="/ai/admin", tags=["AI admin"])


@router.get("/status")
async def ai_status(request: Request, _: StaffMember = Depends(require_staff_role("admin"))) -> dict[str, Any]:
    state = request.app.state
    settings = getattr(state, "settings", None) or get_settings()
    manager = getattr(state, "llm_provider_manager", None)
    rag = getattr(state, "rag", None)
    db = await database_check(getattr(state, "db_pool", None))

    warnings = []
    if db.get("ok") and not db["tables"].get("ai_conversation_state"):
        warnings.append("Table ai_conversation_state is missing: run migrations/002_ai_conversation_state.sql.")
    if db.get("ok") and not db["tables"].get("knowledge_chunks"):
        warnings.append("Table knowledge_chunks is missing: run migrations/001_knowledge_chunks.sql.")
    if rag is None:
        warnings.append("Knowledge base is not configured (database or embedding keys missing).")

    return {
        "providers": await manager.health_status() if manager else {},
        "profiles": manager.profile_names() if manager else [],
        "usage": manager.usage_snapshot() if manager else {},
        "database": db,
        "knowledge_base": {
            "configured": rag is not None,
            "embedding_model": settings.embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
            "reranker": settings.rag_reranker,
            "reranker_model": settings.rag_reranker_model if settings.rag_reranker != "none" else None,
            "query_rewrite": settings.rag_query_rewrite_enabled,
        },
        "chat": {
            "patient_chat": getattr(state, "chat", None) is not None,
            "staff_chat": getattr(state, "staff_chat", None) is not None,
            "conversation_store": settings.conversation_store,
            "scheduling_backend": settings.scheduling_backend,
        },
        "rate_limits": {
            "chat_per_minute": settings.chat_limit_per_minute,
            "chat_per_day": settings.chat_limit_per_day,
            "ip_per_minute": settings.ip_limit_per_minute,
            "admin_per_minute": settings.admin_limit_per_minute,
        },
        "warnings": warnings,
    }
