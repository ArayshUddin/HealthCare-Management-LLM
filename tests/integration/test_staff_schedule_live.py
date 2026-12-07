"""LIVE staff schedule test: real FAST model, real doctors and schedules, the
web app's replace_schedule() / add_time_off(), all inside ONE transaction that
is ROLLED BACK. Where real bookings are affected the test always chooses
"1 = keep", so no appointment is cancelled and no patient is notified, even
inside the transaction. Skipped unless RUN_LIVE_TESTS=1.

    $env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_staff_schedule_live.py -s
"""

from __future__ import annotations

import asyncio
import os
from contextlib import nullcontext
from datetime import timedelta

import psycopg
import pytest

from app.ai.agents.doctor_availability.agent import DoctorAvailabilityAgent, StaffScheduleState
from app.ai.agents.doctor_availability.extraction import StaffScheduleExtractor
from app.ai.llm.factory import create_llm_provider_manager
from app.ai.schedule_admin.models import Actor
from app.ai.schedule_admin.pg_repository import PostgresScheduleAdminRepository
from app.ai.schedule_admin.service import ScheduleAdminService
from app.ai.scheduling.pg_repository import PostgresScheduleRepository
from app.ai.scheduling.service import SchedulingService
from app.core.config import Settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="live test: set RUN_LIVE_TESTS=1"
)


def test_live_staff_schedule_rolled_back() -> None:
    settings = Settings()
    url = settings.supabase_db_url.get_secret_value()
    if not url:
        pytest.skip("SUPABASE_DB_URL is not configured")
    conn = psycopg.connect(url, connect_timeout=15)
    llm = create_llm_provider_manager(settings)
    try:
        admin_id = conn.execute("select id from public.staff where active and role = 'admin' limit 1").fetchone()[0]
        recep_id = conn.execute("select id from public.staff where active and role = 'receptionist' limit 1").fetchone()[0]
        admin = Actor(staff_id=admin_id, role="admin", name="[live-test] admin")
        reception = Actor(staff_id=recep_id, role="receptionist", name="[live-test] reception")

        in_txn = lambda: nullcontext(conn)  # noqa: E731
        admin_service = ScheduleAdminService(PostgresScheduleAdminRepository(in_txn))
        scheduling = SchedulingService(PostgresScheduleRepository(in_txn), lead_time=timedelta(hours=2))
        agent = DoctorAvailabilityAgent(admin_service, scheduling, StaffScheduleExtractor(llm))

        cancelled_before = conn.execute("select count(*) from public.appointments where status='cancelled'").fetchone()[0]

        async def run():
            transcript = []

            async def say(message: str, actor: Actor, state: StaffScheduleState):
                reply = await agent.respond(message, actor, state)
                transcript.append((actor.role, message, reply))
                return reply

            def choose(reply) -> str:
                return "1" if "Reply 1" in reply.text else "yes"  # always KEEP real bookings

            s = StaffScheduleState()
            await say("Show me Dr. Ahmed Raza's working hours", admin, s)
            await say("Who is working next Monday?", admin, s)
            await say("Is Dr. Ahmed free tomorrow?", admin, s)
            denied = await say("Change Dr. Ahmed's Friday schedule to 10 AM - 2 PM", reception, s)

            preview = await say("Change Dr. Ahmed's Friday schedule to 10 AM - 2 PM", admin, s)
            hours = await say(choose(preview), admin, preview.state)
            leave_preview = await say("Dr. Ahmed is on leave next Monday", admin, s)
            leave = await say(choose(leave_preview), admin, leave_preview.state)
            removal_preview = await say("Remove Dr. Ahmed's leave", admin, s)
            removal = await say("yes", admin, removal_preview.state)
            await llm.aclose()
            return transcript, denied, preview, hours, leave_preview, leave, removal

        transcript, denied, preview, hours, leave_preview, leave, removal = asyncio.run(run())
        for role, message, reply in transcript:
            print(f"\n[{role}] {message}\n  -> {reply.outcome}: {reply.text[:400]}")

        assert denied.outcome == "not_permitted"
        assert preview.outcome == "preview" and "Friday hours set to 10:00-14:00" in preview.text
        assert hours.outcome == "applied"
        fri = conn.execute(
            "select start_time::text, end_time::text from public.schedule_windows "
            "where doctor_id = 'doc-ahmed' and weekday = 5"
        ).fetchall()
        assert fri == [("10:00:00", "14:00:00")]
        assert leave_preview.outcome == "preview" and leave.outcome == "applied"
        # "next Monday" must be the coming Monday (regression: the model once said Saturday)
        today = admin_service.today()
        next_monday = today + timedelta(days=(0 - today.weekday()) % 7 or 7)
        assert f"leave from {next_monday:%a} {next_monday.day} {next_monday:%b}" in leave_preview.text, leave_preview.text
        assert removal.outcome == "applied"
        audit = [a for (a,) in conn.execute(
            "select action from public.audit_logs where actor_id = %s and actor_name like '%%(via AI assistant)'",
            (str(admin_id),),
        ).fetchall()]
        assert sorted(audit) == ["schedule.update", "time_off.create", "time_off.delete"]
        cancelled_after = conn.execute("select count(*) from public.appointments where status='cancelled'").fetchone()[0]
        assert cancelled_after == cancelled_before  # KEEP chosen: nothing cancelled
        print("\nOK: views, permission refusal, hours change, leave add/remove applied with audit; "
              "no appointment cancelled. All rolled back.")
    finally:
        conn.rollback()
        conn.close()
