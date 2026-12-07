"""Data access for staff schedule management.

Writes must be atomic: change the schedule / time off, cancel exactly the
appointment ids given (and only if still booked), notify those patients and
write an audit row naming the staff member.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Protocol
from uuid import UUID

from app.ai.schedule_admin.models import Actor, AffectedAppointment, TimeOff, TimeOffKind
from app.ai.scheduling.models import DoctorSchedule, ScheduleWindow
from app.ai.scheduling.repository import InMemoryScheduleRepository


class ScheduleAdminRepository(Protocol):
    async def active_doctors(self) -> list[DoctorSchedule]: ...

    async def time_off(self, doctor_id: str, start: datetime, end: datetime) -> list[TimeOff]: ...

    async def booked(self, doctor_id: str, start: datetime, end: datetime) -> list[AffectedAppointment]:
        """'booked' appointments of the doctor starting in [start, end)."""
        ...

    async def replace_windows(
        self, doctor_id: str, windows: list[ScheduleWindow], cancel_ids: list[UUID], actor: Actor, summary: str
    ) -> list[AffectedAppointment]: ...

    async def add_time_off(
        self, doctor_id: str, kind: TimeOffKind, start: datetime, end: datetime, reason: str | None,
        cancel_ids: list[UUID], actor: Actor, summary: str,
    ) -> list[AffectedAppointment]: ...

    async def remove_time_off(self, doctor_id: str, time_off_id: UUID, actor: Actor, summary: str) -> bool: ...


class InMemoryScheduleAdminRepository:
    """MOCK: works on an InMemoryScheduleRepository so that schedule changes
    are visible to patient booking in the same test."""

    def __init__(self, schedule: InMemoryScheduleRepository) -> None:
        self._schedule = schedule
        self.time_offs: dict[UUID, TimeOff] = {}
        self.audit: list[dict] = []
        self.notifications: list[dict] = []

    async def active_doctors(self) -> list[DoctorSchedule]:
        return await self._schedule.active_doctors()

    async def time_off(self, doctor_id: str, start: datetime, end: datetime) -> list[TimeOff]:
        return sorted(
            (t for t in self.time_offs.values()
             if t.doctor_id in (doctor_id, None) and t.starts_at < end and start < t.ends_at),
            key=lambda t: t.starts_at,
        )

    async def booked(self, doctor_id: str, start: datetime, end: datetime) -> list[AffectedAppointment]:
        return sorted(
            (AffectedAppointment(id=a.id, reference=a.reference, patient_id=a.patient_id,
                                 starts_at=a.starts_at, ends_at=a.ends_at)
             for a in self._schedule.appointments.values()
             if a.doctor_id == doctor_id and a.status == "booked" and start <= a.starts_at < end),
            key=lambda a: a.starts_at,
        )

    def _cancel(self, doctor_id: str, ids: list[UUID]) -> list[AffectedAppointment]:
        cancelled = []
        for appointment_id in ids:
            a = self._schedule.appointments.get(appointment_id)
            if a and a.doctor_id == doctor_id and a.status == "booked":
                self._schedule.appointments[a.id] = a.model_copy(update={"status": "cancelled"})
                cancelled.append(AffectedAppointment(id=a.id, reference=a.reference, patient_id=a.patient_id,
                                                     starts_at=a.starts_at, ends_at=a.ends_at))
                self.notifications.append({"patient_id": a.patient_id, "kind": "cancellation", "reference": a.reference})
        return cancelled

    async def replace_windows(self, doctor_id, windows, cancel_ids, actor, summary):
        doctor = self._schedule._doctors[doctor_id]
        self._schedule._doctors[doctor_id] = doctor.model_copy(update={"windows": list(windows)})
        cancelled = self._cancel(doctor_id, cancel_ids)
        self.audit.append({"action": "schedule.update", "actor_id": str(actor.staff_id), "summary": summary})
        return cancelled

    async def add_time_off(self, doctor_id, kind, start, end, reason, cancel_ids, actor, summary):
        entry = TimeOff(id=uuid.uuid4(), doctor_id=doctor_id, kind=kind, starts_at=start, ends_at=end, reason=reason)
        self.time_offs[entry.id] = entry
        self._schedule._time_off.setdefault(doctor_id, []).append((start, end))
        cancelled = self._cancel(doctor_id, cancel_ids)
        self.audit.append({"action": "time_off.create", "actor_id": str(actor.staff_id), "summary": summary})
        return cancelled

    async def remove_time_off(self, doctor_id, time_off_id, actor, summary):
        entry = self.time_offs.get(time_off_id)
        if entry is None or entry.doctor_id != doctor_id:
            return False
        del self.time_offs[time_off_id]
        self._schedule._time_off[doctor_id].remove((entry.starts_at, entry.ends_at))
        self.audit.append({"action": "time_off.delete", "actor_id": str(actor.staff_id), "summary": summary})
        return True
