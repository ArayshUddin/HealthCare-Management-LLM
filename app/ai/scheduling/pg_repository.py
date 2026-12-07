"""Postgres schedule repository over the web app's tables.

* appointments: inserted with source='ai'; the ``no_double_booking`` exclusion
  constraint is the final guard against overlaps.
* Rescheduling uses the web app's ``reschedule_appointment()`` (atomic cancel +
  insert, same reference; rolls back entirely if the new slot is taken).
* Each change also writes a patient ``notifications`` row and an ``audit_logs``
  row in the same transaction. Notification and audit text never include the
  visit reason (may be sensitive).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
from psycopg import errors
from psycopg.rows import dict_row

from app.ai.scheduling.models import Appointment, DoctorSchedule, ScheduleWindow
from app.ai.scheduling.repository import NotChangeableError, SlotTakenError, new_reference
from app.ai.scheduling.slots import Interval

ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]

_APPOINTMENT_SELECT = """
    select a.id, a.reference, a.patient_id, a.doctor_id, d.name as doctor_name,
           a.starts_at, a.ends_at, a.status, a.reason
    from public.appointments a join public.doctors d on d.id = a.doctor_id
"""
AUDIT_ACTOR_ID = "ai-assistant"
AUDIT_ACTOR_NAME = "AI assistant"


class PostgresScheduleRepository:
    def __init__(self, connection: ConnectionFactory, *, timezone: str = "Asia/Karachi") -> None:
        self._connection = connection
        self._tz = ZoneInfo(timezone)

    async def _run(self, fn: Callable[[psycopg.Connection], Any]) -> Any:
        def work() -> Any:
            with self._connection() as conn:
                return fn(conn)

        return await asyncio.to_thread(work)

    # --- reads -------------------------------------------------------------
    def _load_doctors(self, conn: psycopg.Connection, doctor_id: str | None) -> list[DoctorSchedule]:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "select id, name, specialty, appointment_duration from public.doctors "
                "where active and (%(id)s::text is null or id = %(id)s) order by specialty, name",
                {"id": doctor_id},
            )
            doctors = cur.fetchall()
            cur.execute(
                "select doctor_id, weekday, start_time, end_time from public.schedule_windows "
                "where %(id)s::text is null or doctor_id = %(id)s",
                {"id": doctor_id},
            )
            windows: dict[str, list[ScheduleWindow]] = defaultdict(list)
            for row in cur.fetchall():
                windows[row["doctor_id"]].append(
                    ScheduleWindow(weekday=row["weekday"], start=row["start_time"], end=row["end_time"])
                )
        return [
            DoctorSchedule(
                id=d["id"], name=d["name"], specialty=d["specialty"],
                duration_minutes=d["appointment_duration"] or 20, windows=windows[d["id"]],
            )
            for d in doctors
        ]

    async def doctor(self, doctor_id: str) -> DoctorSchedule | None:
        found = await self._run(lambda conn: self._load_doctors(conn, doctor_id))
        return found[0] if found else None

    async def active_doctors(self) -> list[DoctorSchedule]:
        return await self._run(lambda conn: self._load_doctors(conn, None))

    async def busy_intervals(self, doctor_id: str, start: datetime, end: datetime) -> list[Interval]:
        def query(conn: psycopg.Connection) -> list[Interval]:
            rows = conn.execute(
                """
                select starts_at, ends_at from public.appointments
                 where doctor_id = %(d)s and status = 'booked' and starts_at < %(e)s and ends_at > %(s)s
                union all
                select starts_at, ends_at from public.time_off
                 where (doctor_id = %(d)s or doctor_id is null) and starts_at < %(e)s and ends_at > %(s)s
                """,
                {"d": doctor_id, "s": start, "e": end},
            ).fetchall()
            return [(r[0], r[1]) for r in rows]

        return await self._run(query)

    def _fetch(self, conn: psycopg.Connection, where: str, params: dict) -> list[Appointment]:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"{_APPOINTMENT_SELECT} where {where} order by a.starts_at", params)
            return [Appointment(**row) for row in cur.fetchall()]

    async def get_appointment(self, appointment_id: UUID) -> Appointment | None:
        found = await self._run(lambda conn: self._fetch(conn, "a.id = %(id)s", {"id": appointment_id}))
        return found[0] if found else None

    async def patient_appointments(self, patient_id: UUID, *, from_time: datetime) -> list[Appointment]:
        return await self._run(
            lambda conn: self._fetch(
                conn,
                "a.patient_id = %(p)s and a.status = 'booked' and a.starts_at >= %(t)s",
                {"p": patient_id, "t": from_time},
            )
        )

    # --- writes ------------------------------------------------------------
    def _when(self, appointment: Appointment) -> str:
        return appointment.starts_at.astimezone(self._tz).strftime("%a %d %b %Y, %I:%M %p")

    def _record(self, conn: psycopg.Connection, appointment: Appointment, *, kind: str, title: str, action: str) -> None:
        body = f"{appointment.doctor_name}, {self._when(appointment)}. Reference {appointment.reference}."
        conn.execute(
            "insert into public.notifications (patient_id, kind, title, body, href) values (%s, %s, %s, %s, %s)",
            (appointment.patient_id, kind, title, body, "/patient/appointments"),
        )
        # Web app conventions: actions like "appointment.create", entity = reference.
        conn.execute(
            "insert into public.audit_logs (actor_id, actor_name, action, entity, summary) values (%s, %s, %s, %s, %s)",
            (AUDIT_ACTOR_ID, AUDIT_ACTOR_NAME, action, appointment.reference,
             f"{title} via AI chat: {appointment.doctor_name}, {self._when(appointment)}"),
        )

    async def insert_appointment(
        self, *, patient_id: UUID, doctor_id: str, starts_at: datetime, ends_at: datetime, reason: str
    ) -> Appointment:
        def write(conn: psycopg.Connection) -> Appointment:
            try:
                with conn.transaction():
                    row = conn.execute(
                        """
                        insert into public.appointments
                            (reference, patient_id, doctor_id, starts_at, ends_at, status, reason, source)
                        values (%s, %s, %s, %s, %s, 'booked', %s, 'ai') returning id
                        """,
                        (new_reference(), patient_id, doctor_id, starts_at, ends_at, reason),
                    ).fetchone()
                    appointment = self._fetch(conn, "a.id = %(id)s", {"id": row[0]})[0]
                    self._record(conn, appointment, kind="booking",
                                 title="Appointment booked", action="appointment.create")
                    return appointment
            except errors.ExclusionViolation as exc:
                raise SlotTakenError from exc

        return await self._run(write)

    async def cancel_appointment(self, appointment_id: UUID) -> Appointment:
        def write(conn: psycopg.Connection) -> Appointment:
            with conn.transaction():
                updated = conn.execute(
                    "update public.appointments set status = 'cancelled', cancelled_at = now() "
                    "where id = %s and status = 'booked' returning id",
                    (appointment_id,),
                ).fetchone()
                if updated is None:
                    raise NotChangeableError
                appointment = self._fetch(conn, "a.id = %(id)s", {"id": appointment_id})[0]
                self._record(conn, appointment, kind="cancellation",
                             title="Appointment cancelled", action="appointment.cancel")
                return appointment

        return await self._run(write)

    async def reschedule_appointment(self, appointment_id: UUID, starts_at: datetime, ends_at: datetime) -> Appointment:
        def write(conn: psycopg.Connection) -> Appointment:
            try:
                with conn.transaction():
                    row = conn.execute(
                        "select id from public.reschedule_appointment(%s, %s, %s, 'ai')",
                        (appointment_id, starts_at, ends_at),
                    ).fetchone()
                    appointment = self._fetch(conn, "a.id = %(id)s", {"id": row[0]})[0]
                    self._record(conn, appointment, kind="reschedule",
                                 title="Appointment rescheduled", action="appointment.reschedule")
                    return appointment
            except errors.ExclusionViolation as exc:
                raise SlotTakenError from exc
            except errors.RaiseException as exc:  # 'not_reschedulable'
                raise NotChangeableError from exc

        return await self._run(write)
