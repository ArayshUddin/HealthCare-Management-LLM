"""Scheduling rules. Every write re-validates the request server-side; the
caller (an agent) is never trusted to have checked availability or ownership.

Rules: slots on the doctor's grid within working windows, not overlapping
booked appointments or time off, at least ``lead_time`` from now and at most
``horizon`` ahead. Ownership: a patient can only see or change their own
appointments; any other id looks exactly like a missing one.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from app.ai.scheduling.models import Appointment, DoctorSchedule, OperationResult, Slot
from app.ai.scheduling.repository import NotChangeableError, ScheduleRepository, SlotTakenError, utc_now
from app.ai.scheduling.slots import available_slots, day_bounds

logger = logging.getLogger(__name__)

MAX_REASON_CHARS = 200


class SchedulingService:
    def __init__(
        self,
        repository: ScheduleRepository,
        *,
        timezone: str = "Asia/Karachi",
        lead_time: timedelta = timedelta(hours=2),
        horizon: timedelta = timedelta(days=30),
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._repo = repository
        self.tz = ZoneInfo(timezone)
        self._lead_time = lead_time
        self._horizon = horizon
        self._clock = clock

    def now(self) -> datetime:
        return self._clock()

    def today(self) -> date:
        return self.now().astimezone(self.tz).date()

    async def doctors(self) -> list[DoctorSchedule]:
        return await self._repo.active_doctors()

    async def available_slots(self, doctor_id: str, day: date) -> list[Slot]:
        doctor = await self._repo.doctor(doctor_id)
        if doctor is None:
            return []
        start, end = day_bounds(day, self.tz)
        busy = await self._repo.busy_intervals(doctor_id, start, end)
        return available_slots(
            doctor, day, tz=self.tz, busy=busy, now=self.now(),
            lead_time=self._lead_time, horizon=self._horizon,
        )

    async def next_available(self, doctor_id: str, from_day: date, *, limit: int = 6) -> list[Slot]:
        """Earliest open slots from ``from_day`` within the booking horizon."""
        last_day = (self.now() + self._horizon).astimezone(self.tz).date()
        found: list[Slot] = []
        day = max(from_day, self.today())
        while day <= last_day and len(found) < limit:
            found.extend(await self.available_slots(doctor_id, day))
            day += timedelta(days=1)
        return found[:limit]

    async def upcoming_appointments(self, patient_id: UUID) -> list[Appointment]:
        return await self._repo.patient_appointments(patient_id, from_time=self.now())

    async def _valid_slot(self, doctor_id: str, starts_at: datetime) -> Slot | None:
        if starts_at.tzinfo is None:
            return None
        day = starts_at.astimezone(self.tz).date()
        return next((s for s in await self.available_slots(doctor_id, day) if s.starts_at == starts_at), None)

    async def book(self, patient_id: UUID, doctor_id: str, starts_at: datetime, reason: str) -> OperationResult:
        reason = " ".join(reason.split())[:MAX_REASON_CHARS]
        if not reason:
            return OperationResult.fail("INVALID_REQUEST")
        if await self._repo.doctor(doctor_id) is None:
            return OperationResult.fail("DOCTOR_NOT_FOUND")
        slot = await self._valid_slot(doctor_id, starts_at)
        if slot is None:
            return OperationResult.fail("SLOT_UNAVAILABLE")
        try:
            appointment = await self._repo.insert_appointment(
                patient_id=patient_id, doctor_id=doctor_id,
                starts_at=slot.starts_at, ends_at=slot.ends_at, reason=reason,
            )
        except SlotTakenError:  # lost a race: the database refused the overlap
            return OperationResult.fail("SLOT_UNAVAILABLE")
        logger.info("Appointment booked by AI: %s", appointment.reference)
        return OperationResult.ok(appointment)

    async def _owned_changeable(self, patient_id: UUID, appointment_id: UUID) -> Appointment | OperationResult:
        appointment = await self._repo.get_appointment(appointment_id)
        if appointment is None or appointment.patient_id != patient_id:
            return OperationResult.fail("APPOINTMENT_NOT_FOUND")
        if appointment.status != "booked" or appointment.starts_at <= self.now():
            return OperationResult.fail("NOT_CHANGEABLE")
        return appointment

    async def cancel(self, patient_id: UUID, appointment_id: UUID) -> OperationResult:
        checked = await self._owned_changeable(patient_id, appointment_id)
        if isinstance(checked, OperationResult):
            return checked
        try:
            appointment = await self._repo.cancel_appointment(appointment_id)
        except NotChangeableError:
            return OperationResult.fail("NOT_CHANGEABLE")
        logger.info("Appointment cancelled by AI: %s", appointment.reference)
        return OperationResult.ok(appointment)

    async def reschedule(self, patient_id: UUID, appointment_id: UUID, new_starts_at: datetime) -> OperationResult:
        checked = await self._owned_changeable(patient_id, appointment_id)
        if isinstance(checked, OperationResult):
            return checked
        slot = await self._valid_slot(checked.doctor_id, new_starts_at)
        if slot is None:
            return OperationResult.fail("SLOT_UNAVAILABLE")
        try:
            appointment = await self._repo.reschedule_appointment(appointment_id, slot.starts_at, slot.ends_at)
        except SlotTakenError:
            return OperationResult.fail("SLOT_UNAVAILABLE")
        except NotChangeableError:
            return OperationResult.fail("NOT_CHANGEABLE")
        logger.info("Appointment rescheduled by AI: %s", appointment.reference)
        return OperationResult.ok(appointment)
