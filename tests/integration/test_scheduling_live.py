"""LIVE scheduling + chat-storage tests against the real Supabase database.

Everything runs inside ONE transaction per test that is ROLLED BACK: a
temporary test patient is created, real doctors' real schedules are used, and
nothing is ever committed. Real patients' appointments are never modified.
Test B also calls the real FAST model for message understanding.

While a test runs, rows it touches are locked inside its transaction; tests
are short. Skipped unless RUN_LIVE_TESTS=1.

    $env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_scheduling_live.py -s
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import psycopg
import pytest

from app.ai.agents.scheduler.agent import SchedulerAgent
from app.ai.agents.scheduler.extraction import SchedulerExtractor
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.conversations.pg_store import PostgresConversationStore
from app.ai.conversations.store import AgentState
from app.ai.llm.factory import create_llm_provider_manager
from app.ai.scheduling.pg_repository import PostgresScheduleRepository
from app.ai.scheduling.service import SchedulingService
from app.core.config import Settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="live test: set RUN_LIVE_TESTS=1"
)
MIGRATION_002 = Path(__file__).resolve().parents[2] / "migrations" / "002_ai_conversation_state.sql"


def _connect() -> tuple[Settings, psycopg.Connection]:
    settings = Settings()
    url = settings.supabase_db_url.get_secret_value()
    if not url:
        pytest.skip("SUPABASE_DB_URL is not configured")
    return settings, psycopg.connect(url, connect_timeout=15)


def _test_patient(conn: psycopg.Connection, label: str) -> uuid.UUID:
    return conn.execute(
        "insert into public.patients (full_name, phone) values (%s, %s) returning id",
        (f"[live-test] {label}", f"+920000{uuid.uuid4().int % 10**6:06d}"),
    ).fetchone()[0]


def _service(conn: psycopg.Connection, settings: Settings) -> SchedulingService:
    repo = PostgresScheduleRepository(lambda: nullcontext(conn), timezone=settings.clinic_timezone)
    return SchedulingService(
        repo, timezone=settings.clinic_timezone,
        lead_time=timedelta(minutes=settings.booking_lead_time_minutes),
        horizon=timedelta(days=settings.booking_horizon_days),
    )


def test_live_database_rules_rolled_back() -> None:
    settings, conn = _connect()
    try:
        patient, other = _test_patient(conn, "A"), _test_patient(conn, "B")
        service = _service(conn, settings)

        async def run():
            doctors = await service.doctors()
            doctor = next(d for d in doctors if d.windows)
            slots = await service.next_available(doctor.id, service.today(), limit=3)
            assert len(slots) >= 2, "expected free slots for a real doctor"

            booked = await service.book(patient, doctor.id, slots[0].starts_at, "[live-test] check-up")
            assert booked.success and booked.appointment.reference.startswith("AH-")
            # the database's exclusion constraint / re-validation blocks a double booking
            clash = await service.book(other, doctor.id, slots[0].starts_at, "[live-test] clash")
            assert clash.error == "SLOT_UNAVAILABLE"
            # ownership
            assert (await service.cancel(other, booked.appointment.id)).error == "APPOINTMENT_NOT_FOUND"
            # reschedule via the web app's function keeps the reference
            moved = await service.reschedule(patient, booked.appointment.id, slots[1].starts_at)
            assert moved.success and moved.appointment.reference == booked.appointment.reference
            # moving onto a taken slot fails and keeps the booking
            taken = await service.book(other, doctor.id, slots[2].starts_at, "[live-test] other")
            assert taken.success
            failed = await service.reschedule(patient, moved.appointment.id, slots[2].starts_at)
            assert failed.error == "SLOT_UNAVAILABLE"
            assert [a.id for a in await service.upcoming_appointments(patient)] == [moved.appointment.id]
            cancelled = await service.cancel(patient, moved.appointment.id)
            assert cancelled.success and await service.upcoming_appointments(patient) == []
            return doctor.name, booked.appointment.reference

        doctor_name, reference = asyncio.run(run())

        # (rows in one transaction share now(), so compare without ordering)
        notifications = conn.execute(
            "select kind from public.notifications where patient_id = %s", (patient,)
        ).fetchall()
        assert sorted(k for (k,) in notifications) == ["booking", "cancellation", "reschedule"]
        audit = conn.execute(
            "select action from public.audit_logs where entity = %s and actor_id = 'ai-assistant'", (reference,)
        ).fetchall()
        assert sorted(a for (a,) in audit) == ["appointment.cancel", "appointment.create", "appointment.reschedule"]
        reason_leak = conn.execute(
            "select count(*) from public.notifications where patient_id = %s and body like '%%live-test%%'", (patient,)
        ).fetchone()[0]
        assert reason_leak == 0  # visit reason never copied into notifications

        # chat storage (state table created inside this transaction if missing)
        conn.execute(MIGRATION_002.read_text(encoding="utf-8"))
        store = PostgresConversationStore(lambda: nullcontext(conn))

        async def chat():
            convo = await store.create(patient, "  [live-test]   booking   chat  ")
            await store.append(convo.id, "patient", "book me")
            await store.append(convo.id, "ai", "Which doctor?")
            await store.save_state(convo.id, AgentState(active_agent="scheduler", state={"flow": "book"}))
            await store.save_state(convo.id, AgentState(active_agent="scheduler", state={"flow": "book", "step": "slot"}))
            return (
                convo,
                await store.recent_messages(convo.id, 1),
                await store.list_for_owner(patient, 5),
                await store.list_for_owner(other, 5),
                await store.get_state(convo.id),
            )

        convo, recent, mine, theirs, state = asyncio.run(chat())
        assert convo.owner_id == patient and convo.status == "open"
        assert [m.content for m in recent] == ["Which doctor?"]
        assert [c.id for c in mine] == [convo.id] and theirs == []
        assert state.state == {"flow": "book", "step": "slot"}
        title = conn.execute("select title from public.conversations where id = %s", (convo.id,)).fetchone()[0]
        assert title == "[live-test] booking chat"
        print(f"\nOK: booked/rescheduled/cancelled with {doctor_name} ({reference}); "
              f"double booking blocked; notifications + audit written; chat stored. All rolled back.")
    finally:
        conn.rollback()
        conn.close()


def test_live_scheduler_agent_rolled_back() -> None:
    settings, conn = _connect()
    llm = create_llm_provider_manager(settings)
    try:
        patient = _test_patient(conn, "agent")
        service = _service(conn, settings)
        agent = SchedulerAgent(service, SchedulerExtractor(llm, profile=settings.scheduler_profile))

        async def run():
            transcript = []
            state = SchedulerState()

            async def say(message: str):
                nonlocal state
                reply = await agent.respond(message, patient, state)
                state = reply.state
                transcript.append((message, reply))
                return reply

            await say("I'd like to book an appointment with a skin specialist next week")
            await say("1")
            await say("itchy skin rash")
            booked = await say("yes")
            view = await say("show my appointments")
            await say("Meri appointment agle din shift kar dein")
            if state.step == "slot":
                await say("1")
            moved = await say("haan") if state.step == "confirm" else None
            await say("cancel my appointment")
            cancelled = await say("yes")
            await llm.aclose()
            return transcript, booked, view, moved, cancelled

        transcript, booked, view, moved, cancelled = asyncio.run(run())
        for message, reply in transcript:
            print(f"\nPATIENT: {message}\nAI [{reply.outcome}, {reply.language}]: {reply.text}")

        assert booked.outcome == "booked", booked.text
        assert booked.appointment.reference in booked.text
        assert view.outcome == "listed" and booked.appointment.reference in view.text
        assert moved is not None and moved.outcome == "rescheduled", "reschedule did not complete"
        assert moved.appointment.reference == booked.appointment.reference
        assert cancelled.outcome == "cancelled"
        assert asyncio.run(service.upcoming_appointments(patient)) == []
    finally:
        conn.rollback()
        conn.close()
