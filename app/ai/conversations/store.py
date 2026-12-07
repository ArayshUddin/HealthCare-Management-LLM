"""Conversation store interface + in-memory implementation.

Production uses ``PostgresConversationStore`` (``pg_store.py``) over the web
app's ``conversations`` / ``messages`` tables, plus the AI-owned
``ai_conversation_state`` table for agent workflow state. The in-memory store
is for tests and local runs without a database.

Ownership: a conversation belongs to one patient (``patients.id``); callers
must check ``owner_id`` before reading or appending.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel

SenderType = Literal["patient", "ai", "staff", "system"]


class ConversationRecord(BaseModel):
    id: UUID
    owner_id: UUID  # patients.id
    status: Literal["open", "needs_human", "resolved"] = "open"
    created_at: datetime
    updated_at: datetime


class StoredMessage(BaseModel):
    id: UUID
    conversation_id: UUID
    sender_type: SenderType
    content: str
    created_at: datetime


class AgentState(BaseModel):
    active_agent: str | None = None
    state: dict = {}

    @property
    def active(self) -> bool:
        return self.active_agent is not None


class ConversationStore(Protocol):
    async def create(self, owner_id: UUID, title: str) -> ConversationRecord: ...

    async def get(self, conversation_id: UUID) -> ConversationRecord | None: ...

    async def append(self, conversation_id: UUID, sender_type: SenderType, content: str) -> StoredMessage: ...

    async def recent_messages(self, conversation_id: UUID, limit: int) -> list[StoredMessage]:
        """Oldest-first list of the last ``limit`` messages."""
        ...

    async def all_messages(self, conversation_id: UUID) -> list[StoredMessage]: ...

    async def list_for_owner(self, owner_id: UUID, limit: int) -> list[ConversationRecord]:
        """Most recently updated first."""
        ...

    async def get_state(self, conversation_id: UUID) -> AgentState: ...

    async def save_state(self, conversation_id: UUID, state: AgentState) -> None: ...


class InMemoryConversationStore:
    """For tests and local runs. Data is lost on restart."""

    def __init__(self, *, max_messages_per_conversation: int = 500) -> None:
        self._conversations: dict[UUID, ConversationRecord] = {}
        self._messages: dict[UUID, list[StoredMessage]] = {}
        self._states: dict[UUID, AgentState] = {}
        self._max = max_messages_per_conversation
        self._lock = asyncio.Lock()

    async def create(self, owner_id: UUID, title: str) -> ConversationRecord:
        now = datetime.now(UTC)
        record = ConversationRecord(id=uuid.uuid4(), owner_id=owner_id, created_at=now, updated_at=now)
        async with self._lock:
            self._conversations[record.id] = record
            self._messages[record.id] = []
        return record

    async def get(self, conversation_id: UUID) -> ConversationRecord | None:
        return self._conversations.get(conversation_id)

    async def append(self, conversation_id: UUID, sender_type: SenderType, content: str) -> StoredMessage:
        now = datetime.now(UTC)
        message = StoredMessage(
            id=uuid.uuid4(), conversation_id=conversation_id, sender_type=sender_type,
            content=content, created_at=now,
        )
        async with self._lock:
            if conversation_id not in self._conversations:
                raise KeyError("Unknown conversation.")
            messages = self._messages[conversation_id]
            messages.append(message)
            del messages[: max(0, len(messages) - self._max)]
            record = self._conversations[conversation_id]
            self._conversations[conversation_id] = record.model_copy(update={"updated_at": now})
        return message

    async def recent_messages(self, conversation_id: UUID, limit: int) -> list[StoredMessage]:
        return list(self._messages.get(conversation_id, [])[-limit:]) if limit > 0 else []

    async def all_messages(self, conversation_id: UUID) -> list[StoredMessage]:
        return list(self._messages.get(conversation_id, []))

    async def list_for_owner(self, owner_id: UUID, limit: int) -> list[ConversationRecord]:
        owned = [c for c in self._conversations.values() if c.owner_id == owner_id]
        return sorted(owned, key=lambda c: c.updated_at, reverse=True)[:limit]

    async def get_state(self, conversation_id: UUID) -> AgentState:
        return self._states.get(conversation_id, AgentState()).model_copy(deep=True)

    async def save_state(self, conversation_id: UUID, state: AgentState) -> None:
        self._states[conversation_id] = state.model_copy(deep=True)
