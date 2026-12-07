"""Handoff persistence.

``create`` must do all of this atomically: insert the handoff, mark the
conversation ``needs_human``, add the "Conversation handed to clinic staff."
system message, notify staff and write an audit row, and it must never create
a second open handoff for the same conversation.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from app.ai.handoff.models import Handoff, Priority

SYSTEM_MESSAGE = "Conversation handed to clinic staff."


class HandoffRepository(Protocol):
    async def open_for_conversation(self, conversation_id: UUID) -> Handoff | None: ...

    async def create(
        self, *, conversation_id: UUID, patient_id: UUID, reason: str, priority: Priority
    ) -> tuple[Handoff, bool]:
        """Returns (handoff, created). If an open handoff already exists for
        the conversation, it is returned with created=False."""
        ...


class InMemoryHandoffRepository:
    """MOCK repository for tests and local runs."""

    def __init__(self) -> None:
        self.handoffs: dict[UUID, Handoff] = {}
        self.system_messages: list[tuple[UUID, str]] = []
        self.staff_notifications: list[dict] = []
        self.needs_human: set[UUID] = set()
        self._lock = asyncio.Lock()

    async def open_for_conversation(self, conversation_id: UUID) -> Handoff | None:
        return next(
            (h for h in self.handoffs.values() if h.conversation_id == conversation_id and h.open), None
        )

    async def create(
        self, *, conversation_id: UUID, patient_id: UUID, reason: str, priority: Priority
    ) -> tuple[Handoff, bool]:
        async with self._lock:
            existing = await self.open_for_conversation(conversation_id)
            if existing is not None:
                return existing, False
            handoff = Handoff(
                id=uuid.uuid4(), conversation_id=conversation_id, patient_id=patient_id,
                reason=reason, priority=priority, status="pending", created_at=datetime.now(UTC),
            )
            self.handoffs[handoff.id] = handoff
            self.needs_human.add(conversation_id)
            self.system_messages.append((conversation_id, SYSTEM_MESSAGE))
            self.staff_notifications.append({"kind": "handoff", "priority": priority, "reason": reason})
            return handoff, True

    def set_status(self, handoff_id: UUID, status: str) -> None:
        """Test helper: simulate staff updating the handoff."""
        self.handoffs[handoff_id] = self.handoffs[handoff_id].model_copy(update={"status": status})
