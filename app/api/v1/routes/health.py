"""Public health check: overall status and up/down per component, no details.

"ok" when chat can answer; "degraded" when something non-essential or one
dependency is down; "unavailable" when no LLM provider or no database.
Limited per IP (each call pings the database).
"""

from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from app.api.deps import limit_by_ip
from app.core.health import REQUIRED_TABLES, database_check, llm_ok

router = APIRouter(prefix="/ai", tags=["AI"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    service: str
    components: dict[str, bool]


@router.get("/health", response_model=HealthResponse, dependencies=[Depends(limit_by_ip)])
async def health_check(request: Request) -> HealthResponse:
    state = request.app.state
    manager = getattr(state, "llm_provider_manager", None)
    llm = llm_ok(await manager.health_status()) if manager is not None else False
    db = await database_check(getattr(state, "db_pool", None))
    components = {
        "llm": llm,
        "database": db["ok"],
        "schema": db["ok"] and all(db["tables"].get(t) for t in REQUIRED_TABLES),
        "knowledge_base": getattr(state, "rag", None) is not None,
        "patient_chat": getattr(state, "chat", None) is not None,
        "staff_chat": getattr(state, "staff_chat", None) is not None,
    }
    if not (components["llm"] and components["database"]):
        status = "unavailable"
    elif all(components.values()):
        status = "ok"
    else:
        status = "degraded"
    return HealthResponse(status=status, service="clinic-ai", components=components)
