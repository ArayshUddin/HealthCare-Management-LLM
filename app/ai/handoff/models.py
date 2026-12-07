from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

HandoffStatus = Literal["pending", "assigned", "in_progress", "resolved", "reopened"]
Priority = Literal["low", "normal", "high", "urgent"]
HandoffKind = Literal["human_request", "complaint", "repeated_failure"]

OPEN_STATUSES: frozenset[str] = frozenset({"pending", "assigned", "in_progress", "reopened"})


class Handoff(BaseModel):
    id: UUID
    conversation_id: UUID
    patient_id: UUID
    reason: str
    priority: Priority
    status: HandoffStatus
    created_at: datetime

    @property
    def open(self) -> bool:
        return self.status in OPEN_STATUSES


class HandoffResult(BaseModel):
    """What actually happened; the agent reports only this."""

    handoff: Handoff | None
    created: bool  # False: an open handoff already existed (or creation failed)
    failed: bool = False
