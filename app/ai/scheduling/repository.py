"""Data access for scheduling. Two implementations:

* ``InMemoryScheduleRepository``: MOCK for tests and offline development.
  Enforces the same no-overlap rule as the database.
* ``PostgresScheduleRepository`` (``pg_repository.py``): the web app's tables.
"""

from __future__ import annotations

import asyncio
import secrets
import string
import uuid
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from app.ai.scheduling.models import Appointment, DoctorSchedule
from app.ai.scheduling.slots import Interval

_REFERENCE_ALPHABET = string.ascii_uppercase + string.digits


def new_reference() -> str:
    """Same shape as the web app's references, e.g. AH-40R7M."""
    return "AH-" + "".join(secrets.choice(_REFERENCE_ALPHABET) for _ in range(5))


class SlotTakenError(Exception):
    """The database (or mock) rejected an overlapping booking."""


class NotChangeableError(Exception):
    """Appointment is no longer 'booked'."""


class ScheduleRepository(Protocol):
    async def doctor(self, doctor_id: str) -> DoctorSchedule | None: ...

    async def active_doctors(self) -> list[DoctorSchedule]: ...

    async def busy_intervals(self, doctor_id: str, start: datetime, end: datetime) -> list[Interval]:
        """Booked appointments and doctor time off overlapping [start, end)."""
        ...

    async def get_appointment(self, appointment_id: UUID) -> Appointment | None: ...

    async def patient_appointments(self, patient_id: UUID, *, from_time: datetime) -> list[Appointment]:
        """The patient's 'booked' appointments starting at or after from_time."""
        ...

    async def insert_appointment(
        self, *, patient_id: UUID, doctor_id: str, starts_at: datetime, ends_at: datetime, reason: str
    ) -> Appointment: ...

    async def cancel_appointment(self, appointment_id: UUID) -> Appointment: ...

    async def reschedule_appointment(
        self, appointment_id: UUID, starts_at: datetime, ends_at: datetime
    ) -> Appointment: ...


class InMemoryScheduleRepository:
    """MOCK repository. Not for production."""

    def __init__(self, doctors: list[DoctorSchedule], time_off: dict[str, list[Interval]] | None = None) -> None:
        self._doctors = {d.id: d for d in doctors}
        self._time_off = time_off or {}
        self.appointments: dict[UUID, Appointment] = {}
        self._lock = asyncio.Lock()

    async def doctor(self, doctor_id: str) -> DoctorSchedule | None:
        return self._doctors.get(doctor_id)

    async def active_doctors(self) -> list[DoctorSchedule]:
        return list(self._doctors.values())

    def _booked(self, doctor_id: str) -> list[Appointment]:
        return [a for a in self.appointments.values() if a.doctor_id == doctor_id and a.status == "booked"]

    async def busy_intervals(self, doctor_id: str, start: datetime, end: datetime) -> list[Interval]:
        busy = [(a.starts_at, a.ends_at) for a in self._booked(doctor_id)]
        busy += self._time_off.get(doctor_id, [])
        return [(s, e) for s, e in busy if s < end and start < e]

    async def get_appointment(self, appointment_id: UUID) -> Appointment | None:
        return self.appointments.get(appointment_id)

    async def patient_appointments(self, patient_id: UUID, *, from_time: datetime) -> list[Appointment]:
        return sorted(
            (a for a in self.appointments.values()
             if a.patient_id == patient_id and a.status == "booked" and a.starts_at >= from_time),
            key=lambda a: a.starts_at,
        )

    def _check_free(self, doctor_id: str, starts_at: datetime, ends_at: datetime, ignore: UUID | None = None) -> None:
        for a in self._booked(doctor_id):
            if a.id != ignore and a.starts_at < ends_at and starts_at < a.ends_at:
                raise SlotTakenError

    async def insert_appointment(
        self, *, patient_id: UUID, doctor_id: str, starts_at: datetime, ends_at: datetime, reason: str
    ) -> Appointment:
        async with self._lock:
            self._check_free(doctor_id, starts_at, ends_at)
            appointment = Appointment(
                id=uuid.uuid4(), reference=new_reference(), patient_id=patient_id, doctor_id=doctor_id,
                doctor_name=self._doctors[doctor_id].name, starts_at=starts_at, ends_at=ends_at,
                status="booked", reason=reason,
            )
            self.appointments[appointment.id] = appointment
            return appointment

    async def cancel_appointment(self, appointment_id: UUID) -> Appointment:
        async with self._lock:
            current = self.appointments[appointment_id]
            if current.status != "booked":
                raise NotChangeableError
            updated = current.model_copy(update={"status": "cancelled"})
            self.appointments[appointment_id] = updated
            return updated

    async def reschedule_appointment(self, appointment_id: UUID, starts_at: datetime, ends_at: datetime) -> Appointment:
        # Mirrors the web app's reschedule_appointment(): atomic cancel + insert
        # with the same reference; the old booking survives if the new slot is taken.
        async with self._lock:
            old = self.appointments[appointment_id]
            if old.status != "booked":
                raise NotChangeableError
            self._check_free(old.doctor_id, starts_at, ends_at, ignore=old.id)
            self.appointments[old.id] = old.model_copy(update={"status": "cancelled"})
            new = old.model_copy(update={"id": uuid.uuid4(), "starts_at": starts_at, "ends_at": ends_at, "status": "booked"})
            self.appointments[new.id] = new
            return new


def utc_now() -> datetime:
    return datetime.now(UTC)
