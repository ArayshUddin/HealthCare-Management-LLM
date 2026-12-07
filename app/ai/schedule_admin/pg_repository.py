"""Postgres repository for staff schedule management, using the web app's own
functions so behaviour matches its dashboard:

* public.replace_schedule(doctor, windows jsonb, cancel_ids) -> cancelled rows
* public.add_time_off(doctor, kind, start, end, reason, cancel_ids) -> cancelled rows
Both only cancel ids that are still 'booked'. In the same transaction each
cancelled patient gets a 'cancellation' notification, and an audit row names
the staff member ("<name> (via AI assistant)"), following the web app's
'schedule.update' / 'time_off.create' actions.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.ai.schedule_admin.models import Actor, AffectedAppointment, TimeOff, TimeOffKind
from app.ai.scheduling.models import DoctorSchedule, ScheduleWindow
from app.ai.scheduling.pg_repository import PostgresScheduleRepository

ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]


class PostgresScheduleAdminRepository:
    def __init__(self, connection: ConnectionFactory, *, timezone: str = "Asia/Karachi") -> None:
        self._connection = connection
        self._tz = ZoneInfo(timezone)
        self._schedule = PostgresScheduleRepository(connection, timezone=timezone)

    async def _run(self, fn: Callable[[psycopg.Connection], Any]) -> Any:
        def work() -> Any:
            with self._connection() as conn:
                return fn(conn)

        return await asyncio.to_thread(work)

    async def active_doctors(self) -> list[DoctorSchedule]:
        return await self._schedule.active_doctors()

    async def time_off(self, doctor_id: str, start: datetime, end: datetime) -> list[TimeOff]:
        def read(conn: psycopg.Connection) -> list[TimeOff]:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "select id, doctor_id, kind, starts_at, ends_at, reason from public.time_off "
                    "where (doctor_id = %s or doctor_id is null) and starts_at < %s and ends_at > %s "
                    "order by starts_at",
                    (doctor_id, end, start),
                )
                return [TimeOff(**r) for r in cur.fetchall()]

        return await self._run(read)

    async def booked(self, doctor_id: str, start: datetime, end: datetime) -> list[AffectedAppointment]:
        def read(conn: psycopg.Connection) -> list[AffectedAppointment]:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "select id, reference, patient_id, starts_at, ends_at from public.appointments "
                    "where doctor_id = %s and status = 'booked' and starts_at >= %s and starts_at < %s "
                    "order by starts_at",
                    (doctor_id, start, end),
                )
                return [AffectedAppointment(**r) for r in cur.fetchall()]

        return await self._run(read)

    def _after_change(
        self, conn: psycopg.Connection, rows: list[dict], doctor_id: str, actor: Actor, action: str, summary: str
    ) -> list[AffectedAppointment]:
        cancelled = [AffectedAppointment(**{k: r[k] for k in ("id", "reference", "patient_id", "starts_at", "ends_at")})
                     for r in rows]
        name = conn.execute("select name from public.doctors where id = %s", (doctor_id,)).fetchone()[0]
        for a in cancelled:
            when = a.starts_at.astimezone(self._tz).strftime("%a %d %b %Y, %I:%M %p")
            conn.execute(
                "insert into public.notifications (patient_id, kind, title, body, href) values (%s, 'cancellation', %s, %s, %s)",
                (a.patient_id, "Appointment cancelled",
                 f"Your appointment with {name} on {when} (ref {a.reference}) was cancelled because the "
                 "doctor's schedule changed. Please book a new time.", "/patient/appointments"),
            )
        conn.execute(
            "insert into public.audit_logs (actor_id, actor_name, action, entity, summary) values (%s, %s, %s, %s, %s)",
            (str(actor.staff_id), f"{actor.name} (via AI assistant)", action, doctor_id, summary),
        )
        return cancelled

    async def replace_windows(
        self, doctor_id: str, windows: list[ScheduleWindow], cancel_ids: list[UUID], actor: Actor, summary: str
    ) -> list[AffectedAppointment]:
        payload = [{"weekday": w.weekday, "start": f"{w.start:%H:%M}", "end": f"{w.end:%H:%M}"} for w in windows]

        def write(conn: psycopg.Connection) -> list[AffectedAppointment]:
            with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
                cur.execute("select * from public.replace_schedule(%s, %s, %s::uuid[])",
                            (doctor_id, Jsonb(payload), cancel_ids))
                rows = cur.fetchall()
                return self._after_change(conn, rows, doctor_id, actor, "schedule.update", summary)

        return await self._run(write)

    async def add_time_off(
        self, doctor_id: str, kind: TimeOffKind, start: datetime, end: datetime, reason: str | None,
        cancel_ids: list[UUID], actor: Actor, summary: str,
    ) -> list[AffectedAppointment]:
        def write(conn: psycopg.Connection) -> list[AffectedAppointment]:
            with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
                cur.execute("select * from public.add_time_off(%s, %s, %s, %s, %s, %s::uuid[])",
                            (doctor_id, kind, start, end, reason, cancel_ids))
                rows = cur.fetchall()
                return self._after_change(conn, rows, doctor_id, actor, "time_off.create", summary)

        return await self._run(write)

    async def remove_time_off(self, doctor_id: str, time_off_id: UUID, actor: Actor, summary: str) -> bool:
        def write(conn: psycopg.Connection) -> bool:
            with conn.transaction():
                deleted = conn.execute(
                    "delete from public.time_off where id = %s and doctor_id = %s returning id", (time_off_id, doctor_id)
                ).fetchone()
                if deleted is None:
                    return False
                self._after_change(conn, [], doctor_id, actor, "time_off.delete", summary)
                return True

        return await self._run(write)
