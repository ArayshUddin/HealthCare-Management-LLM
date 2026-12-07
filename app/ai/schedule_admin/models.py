from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from app.ai.scheduling.models import ScheduleWindow

TimeOffKind = Literal["leave", "holiday", "block"]
ChangeKind = Literal["set_weekday_hours", "add_time_off", "remove_time_off"]
EDITOR_ROLES = frozenset({"admin", "schedule_manager"})


class TimeOff(BaseModel):
    id: UUID
    doctor_id: str | None
    kind: TimeOffKind
    starts_at: datetime
    ends_at: datetime
    reason: str | None = None


class AffectedAppointment(BaseModel):
    id: UUID
    reference: str
    patient_id: UUID
    starts_at: datetime
    ends_at: datetime


class ScheduleChange(BaseModel):
    """A validated, previewed change waiting for explicit confirmation."""

    kind: ChangeKind
    doctor_id: str
    weekday: int | None = None  # set_weekday_hours: 0 = Sunday ... 6 = Saturday
    windows: list[ScheduleWindow] = []  # set_weekday_hours: new windows for that weekday ([] = day off)
    starts_at: datetime | None = None  # add_time_off
    ends_at: datetime | None = None
    time_off_kind: TimeOffKind | None = None
    reason: str | None = None
    time_off_id: UUID | None = None  # remove_time_off
    affected_ids: list[UUID] = []


class Actor(BaseModel):
    """The staff member applying a change (recorded in the audit log)."""

    staff_id: UUID
    role: str
    name: str = "Staff member"


class ApplyResult(BaseModel):
    applied: bool
    stale: bool = False  # bookings changed since the preview: re-confirm
    cancelled: list[AffectedAppointment] = []
    kept: list[AffectedAppointment] = []
    affected: list[AffectedAppointment] = []  # current affected list (when stale)


class ScheduleValidationError(ValueError):
    """Invalid change; the message is safe to show to staff."""


class SchedulePermissionError(PermissionError):
    """Role may not change schedules."""
