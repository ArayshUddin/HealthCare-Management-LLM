"""Staff AI chat: doctor schedules and availability, plus clinic questions.

Any active staff member can view; only admin / schedule_manager can change
schedules (enforced by the schedule service, not by this route or the LLM).
"""

from __future__ import annotations

import logging

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.ai.llm.errors import LLMProviderError
from app.ai.schedule_admin.models import Actor
from app.ai.services.chat_service import EmptyMessageError
from app.ai.services.staff_chat_service import StaffChatService
from app.api.deps import get_current_staff
from app.core.auth import StaffMember
from app.core.rate_limit import enforce

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai/staff", tags=["AI staff chat"])


class StaffChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


class StaffChatResponse(BaseModel):
    response: str
    agent: str  # doctor_availability | receptionist | safety
    outcome: str
    pending_change: bool  # a previewed change is waiting for 1 / 2 / YES / NO


def get_staff_chat(request: Request) -> StaffChatService:
    service: StaffChatService | None = getattr(request.app.state, "staff_chat", None)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Staff chat is not configured.")
    return service


@router.post("/chat", response_model=StaffChatResponse)
async def staff_chat(
    body: StaffChatRequest,
    request: Request,
    member: StaffMember = Depends(get_current_staff),
    service: StaffChatService = Depends(get_staff_chat),
) -> StaffChatResponse:
    enforce(request.app.state.rate_limits.admin, f"staff:{member.user_id}")
    actor = Actor(staff_id=member.user_id, role=member.role, name=member.name)
    try:
        turn = await service.handle(actor, body.message)
    except EmptyMessageError as exc:
        raise HTTPException(422, "Message is empty.") from exc
    except (LLMProviderError, psycopg.Error) as exc:
        logger.warning("Staff chat failed: %s", type(exc).__name__)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "The assistant is temporarily unavailable.") from exc
    return StaffChatResponse(response=turn.text, agent=turn.agent, outcome=turn.outcome,
                             pending_change=turn.pending_change)
