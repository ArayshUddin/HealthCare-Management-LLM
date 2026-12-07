"""Scheduler workflow state, persisted per conversation between messages."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

Flow = Literal["book", "cancel", "reschedule"]
Step = Literal["doctor", "slot", "reason", "confirm", "pick_appointment"]


class SchedulerState(BaseModel):
    flow: Flow | None = None
    step: Step | None = None
    doctor_id: str | None = None
    doctor_options: list[str] = []  # doctor ids offered when the request was ambiguous
    day: date | None = None
    offered_slots: list[datetime] = []
    slot: datetime | None = None
    reason: str | None = None
    offered_appointments: list[UUID] = []
    appointment_id: UUID | None = None
    shown_options: list[str] = []  # the numbered lines last shown (context for extraction)
    language: Literal["en", "ur", "roman_ur"] | None = None  # kept for short replies like "1" or "haan"
    unclear_turns: int = 0  # consecutive replies we could not understand

    @property
    def active(self) -> bool:
        return self.flow is not None
