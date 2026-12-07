from __future__ import annotations

from datetime import datetime, time
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

AppointmentStatus = Literal["booked", "cancelled", "completed", "no_show"]
ErrorCode = Literal[
    "SLOT_UNAVAILABLE",  # taken, outside hours, too soon, too far, or off-grid
    "APPOINTMENT_NOT_FOUND",  # unknown OR not the patient's (same code on purpose)
    "NOT_CHANGEABLE",  # not in 'booked' status, or already started
    "DOCTOR_NOT_FOUND",
    "INVALID_REQUEST",
]


class ScheduleWindow(BaseModel):
    weekday: int  # 0 = Sunday ... 6 = Saturday (JavaScript getDay, as the web app stores it)
    start: time
    end: time


class DoctorSchedule(BaseModel):
    id: str
    name: str
    specialty: str
    duration_minutes: int
    windows: list[ScheduleWindow]


class Slot(BaseModel):
    doctor_id: str
    starts_at: datetime  # timezone-aware
    ends_at: datetime


class Appointment(BaseModel):
    id: UUID
    reference: str
    patient_id: UUID
    doctor_id: str
    doctor_name: str
    starts_at: datetime
    ends_at: datetime
    status: AppointmentStatus
    reason: str


class OperationResult(BaseModel):
    success: bool
    appointment: Appointment | None = None
    error: ErrorCode | None = None

    @classmethod
    def ok(cls, appointment: Appointment) -> OperationResult:
        return cls(success=True, appointment=appointment)

    @classmethod
    def fail(cls, error: ErrorCode) -> OperationResult:
        return cls(success=False, error=error)
