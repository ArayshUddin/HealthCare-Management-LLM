"""Patient-facing AI chat.

Only signed-in patients (``patients.user_id``) can chat; the patient is taken
from the verified token, never from the request. Conversations are visible
only to their patient (others get 404, so ids cannot be probed). Responses
carry no retrieval scores and no provider/model details.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Literal
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.ai.agents.receptionist.agent import SourceRef
from app.ai.language import Language
from app.ai.llm.errors import LLMProviderError
from app.ai.services.chat_service import ChatService, ConversationNotFoundError, EmptyMessageError
from app.api.deps import get_chat, get_current_patient, limit_chat
from app.core.auth import AuthenticatedUser

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai", tags=["AI chat"])


class ChatRequest(BaseModel):
    conversation_id: UUID | None = None
    message: str = Field(min_length=1, max_length=1000)


class AppointmentOut(BaseModel):
    id: UUID
    reference: str
    doctor_name: str
    starts_at: datetime
    ends_at: datetime
    status: str


class ChatResponse(BaseModel):
    conversation_id: UUID
    message_id: UUID
    response: str
    agent: str  # receptionist | scheduler | handoff | safety
    outcome: str
    language: Language
    handoff_required: bool = False  # true while clinic staff own the conversation
    sources: list[SourceRef] = []
    appointment: AppointmentOut | None = None  # set after a booking, cancellation or reschedule


class MessageOut(BaseModel):
    id: UUID
    sender_type: Literal["patient", "ai", "staff", "system"]
    content: str
    created_at: datetime


class ConversationOut(BaseModel):
    id: UUID
    status: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")


def _unavailable(exc: Exception) -> HTTPException:
    logger.warning("Chat request failed: %s", type(exc).__name__)
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "The assistant is temporarily unavailable. Please try again shortly.",
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    user: AuthenticatedUser = Depends(limit_chat),
    service: ChatService = Depends(get_chat),
) -> ChatResponse:
    try:
        turn = await service.handle(user.patient_id, body.message, body.conversation_id)
    except EmptyMessageError as exc:
        raise HTTPException(422, "Message is empty.") from exc
    except ConversationNotFoundError as exc:
        raise _not_found() from exc
    except (LLMProviderError, psycopg.Error) as exc:
        raise _unavailable(exc) from exc
    appointment = AppointmentOut(**turn.appointment.model_dump()) if turn.appointment else None
    return ChatResponse(
        conversation_id=turn.conversation_id,
        message_id=turn.message_id,
        response=turn.text,
        agent=turn.agent,
        outcome=turn.outcome,
        language=turn.language,
        handoff_required=turn.handoff_required,
        sources=turn.sources,
        appointment=appointment,
    )


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(
    limit: int = Query(default=20, ge=1, le=100),
    user: AuthenticatedUser = Depends(get_current_patient),
    service: ChatService = Depends(get_chat),
) -> list[ConversationOut]:
    try:
        records = await service.store.list_for_owner(user.patient_id, limit)
    except psycopg.Error as exc:
        raise _unavailable(exc) from exc
    return [ConversationOut(**r.model_dump(include={"id", "status", "created_at", "updated_at"})) for r in records]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: UUID,
    user: AuthenticatedUser = Depends(get_current_patient),
    service: ChatService = Depends(get_chat),
) -> ConversationDetail:
    try:
        record = await service.owned_conversation(conversation_id, user.patient_id)
        messages = await service.store.all_messages(record.id)
    except ConversationNotFoundError as exc:
        raise _not_found() from exc
    except psycopg.Error as exc:
        raise _unavailable(exc) from exc
    return ConversationDetail(
        **record.model_dump(include={"id", "status", "created_at", "updated_at"}),
        messages=[MessageOut(**m.model_dump(include={"id", "sender_type", "content", "created_at"})) for m in messages],
    )
