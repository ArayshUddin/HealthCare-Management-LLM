"""AI8 doctor availability agent + staff chat endpoint."""

import asyncio
import json
import uuid
from datetime import date
from httpx import ASGITransport, AsyncClient

from app.ai.agents.doctor_availability.agent import DoctorAvailabilityAgent, StaffScheduleState
from app.ai.agents.doctor_availability.extraction import StaffScheduleExtractor, quick_extract
from app.ai.agents.graph import ChatGraph
from app.ai.agents.receptionist.agent import ReceptionistAgent
from app.ai.agents.router import MessageRouter
from app.ai.rag.pipeline import RAGSearchService
from app.ai.rag.retrieval import HybridRetriever
from app.ai.schedule_admin.models import Actor
from app.ai.schedule_admin.repository import InMemoryScheduleAdminRepository
from app.ai.schedule_admin.service import ScheduleAdminService
from app.ai.services.staff_chat_service import StaffChatService
from app.core.auth import AuthError, AuthService, StaffMember
from app.core.config import Settings
from app.main import create_app
from tests.support.llm import ScriptedLLM
from tests.support.rag import ingest_fixtures
from tests.support.scheduling import NOW, OTHER_PATIENT, PATIENT, at, make_service

ADMIN = Actor(staff_id=uuid.uuid4(), role="admin", name="Admin A")
RECEPTION = Actor(staff_id=uuid.uuid4(), role="receptionist", name="Reception R")


def js(**values) -> str:
    return json.dumps(values)


class Desk:
    """Drives the agent like the staff chat service does."""

    def __init__(self, *llm_outputs, actor: Actor = ADMIN) -> None:
        self.scheduling, schedule_repo = make_service()
        self.repo = InMemoryScheduleAdminRepository(schedule_repo)
        self.admin = ScheduleAdminService(self.repo, clock=lambda: NOW)
        self.llm = ScriptedLLM(*llm_outputs)
        self.agent = DoctorAvailabilityAgent(self.admin, self.scheduling, StaffScheduleExtractor(self.llm))
        self.actor = actor
        self.state = StaffScheduleState()

    def say(self, message: str):
        reply = asyncio.run(self.agent.respond(message, self.actor, self.state))
        self.state = reply.state
        return reply

    def book(self, patient, doctor, when):
        return asyncio.run(self.scheduling.book(patient, doctor, when, "check-up")).appointment


# --- views ------------------------------------------------------------------------

def test_view_schedule() -> None:
    reply = Desk(js(intent="view_schedule", doctor="Cardiology")).say("Show me the cardiologist's hours")
    assert reply.outcome == "shown"
    assert "Mon: 09:00-13:00, 14:00-17:00" in reply.text and "Sun: off" in reply.text and "Tue: off" in reply.text


def test_availability_uses_real_slot_rules() -> None:
    reply = Desk(js(intent="availability", doctor="Dr. Sana", date="2026-12-09")).say("Is Dr Sana free on Wednesday?")
    assert "14 free slots" in reply.text and "09:00" in reply.text


def test_who_is_working() -> None:
    reply = Desk(js(intent="who_is_working", date="2026-12-08")).say("Who works on Tuesday?")
    assert "Dr. Ahmed Raza" in reply.text and "Dr. Ayesha Malik" in reply.text
    assert "Dr. Sana Iqbal" not in reply.text


def test_receptionist_can_view_but_not_change() -> None:
    desk = Desk(js(intent="set_hours", doctor="Dr. Sana", weekday="friday", windows=[{"start": "10:00", "end": "14:00"}]),
                actor=RECEPTION)
    reply = desk.say("Change Dr Sana's Friday to 10-2")
    assert reply.outcome == "not_permitted" and "cannot change" in reply.text
    assert desk.repo.audit == [] and not desk.state.active


# --- changes ----------------------------------------------------------------------

FRIDAY_10_2 = js(intent="set_hours", doctor="Dr. Sana", weekday="friday", windows=[{"start": "10:00", "end": "14:00"}])


def test_hours_change_with_affected_keep() -> None:
    desk = Desk(FRIDAY_10_2)
    outside = desk.book(PATIENT, "doc-cardio", at(11, 9))
    preview = desk.say("Change Dr. Sana's Friday schedule to 10 AM-2 PM")
    assert preview.outcome == "preview"
    assert "Friday hours set to 10:00-14:00 (currently 09:00-13:00, 14:00-17:00)" in preview.text
    assert outside.reference in preview.text and "Reply 1" in preview.text

    assert "affects booked appointments" in desk.say("yes").text  # must choose keep or cancel
    done = desk.say("1")
    assert done.outcome == "applied" and f"Kept 1 affected appointment(s): {outside.reference}" in done.text
    assert desk.repo.notifications == [] and desk.repo.audit[0]["action"] == "schedule.update"
    assert len(desk.llm.calls) == 1


def test_hours_change_with_cancel_notifies_patients() -> None:
    desk = Desk(FRIDAY_10_2)
    outside = desk.book(PATIENT, "doc-cardio", at(11, 9))
    desk.say("Change Dr. Sana's Friday schedule to 10 AM-2 PM")
    done = desk.say("2")
    assert f"Cancelled 1 appointment(s) and notified the patients: {outside.reference}" in done.text
    assert desk.repo.notifications[0]["patient_id"] == PATIENT


def test_no_discards() -> None:
    desk = Desk(FRIDAY_10_2)
    desk.say("Change Dr. Sana's Friday schedule to 10 AM-2 PM")
    assert desk.say("no").outcome == "discarded" and desk.repo.audit == []


def test_time_off_partial_day_and_removal() -> None:
    desk = Desk(
        js(intent="add_time_off", doctor="Dr. Sana", date="2026-12-09", start_time="12:00", end_time="17:00", kind="block"),
        js(intent="remove_time_off", doctor="Dr. Sana"),
    )
    preview = desk.say("Block Dr. Sana on Wednesday afternoon")
    assert "block from Wed 9 Dec 2026, 12:00 to Wed 9 Dec 2026, 17:00" in preview.text
    assert "No booked appointments are affected" in preview.text
    assert desk.say("yes").outcome == "applied"
    wednesday = asyncio.run(desk.scheduling.available_slots("doc-cardio", date(2026, 12, 9)))
    # blocked from 12:00: only 09:00-11:30 slots remain (12:00 and 12:30 fall in the block)
    assert {s.starts_at.astimezone(at(9, 9).tzinfo).hour for s in wednesday} == {9, 10, 11}
    removal = desk.say("Remove Dr. Sana's block")
    assert removal.outcome == "preview" and "time off removed" in removal.text
    assert desk.say("yes").outcome == "applied"
    assert [e["action"] for e in desk.repo.audit] == ["time_off.create", "time_off.delete"]


def test_ambiguous_department_asks_which_doctor_then_continues() -> None:
    desk = Desk(js(intent="view_schedule", doctor="General Medicine"))
    ask = desk.say("show the GP schedule")
    assert "Several doctors match" in ask.text
    shown = desk.say("2")
    assert shown.outcome == "shown" and shown.text.startswith("Dr. Shahriyar Ali")


def test_invalid_change_is_explained() -> None:
    desk = Desk(js(intent="set_hours", doctor="Dr. Sana", weekday="friday", windows=[{"start": "14:00", "end": "10:00"}]))
    reply = desk.say("Friday 2pm to 10am")
    assert reply.outcome == "invalid" and "end after the start" in reply.text


def test_stale_preview_requires_new_confirmation() -> None:
    desk = Desk(FRIDAY_10_2)
    preview = desk.say("Change Dr. Sana's Friday schedule to 10 AM-2 PM")
    assert "No booked appointments" in preview.text
    late = desk.book(OTHER_PATIENT, "doc-cardio", at(11, 16))
    stale = desk.say("yes")
    assert stale.outcome == "stale" and late.reference in stale.text and desk.repo.audit == []
    assert desk.say("1").outcome == "applied"


def test_non_schedule_message_is_handed_back() -> None:
    assert Desk(js(intent="other")).say("What is the consultation fee policy?").outcome == "not_schedule"


def test_truncated_json_is_repaired() -> None:
    # Regression from the live run: output budget reached before the closing brace.
    raw = '{"intent":"add_time_off","doctor":"Dr. Sana","date":"2026-12-09","kind":"leave","reason":null'
    reply = Desk(raw).say("Dr. Sana is on leave on Wednesday")
    assert reply.outcome == "preview" and "leave from Wed 9 Dec 2026" in reply.text


def test_quick_extract() -> None:
    assert quick_extract("1", has_pending=True, picking=False).decision == "keep"
    assert quick_extract("2", has_pending=True, picking=False).decision == "cancel"
    assert quick_extract("discard", has_pending=True, picking=False).decision == "no"
    assert quick_extract("3", has_pending=False, picking=True).choice == 3
    assert quick_extract("Dr Sana is off Friday", has_pending=False, picking=False) is None


# --- endpoint -----------------------------------------------------------------------

STAFF = {"admin": ("admin", uuid.uuid4()), "reception": ("receptionist", uuid.uuid4())}
PATIENT_USER = uuid.uuid4()


class FakeVerifier:
    async def verify(self, token):
        if token in STAFF:
            return STAFF[token][1]
        if token == "patient":
            return PATIENT_USER
        raise AuthError("Invalid or expired access token.")

    async def aclose(self):
        return None


class FakeStaff:
    async def get(self, user_id):
        for role, uid in STAFF.values():
            if uid == user_id:
                return StaffMember(user_id=uid, role=role, active=True, name=f"{role} user")
        return None


def _app(*llm_outputs):
    async def search():
        kb, embedder, _ = await ingest_fixtures(["clinic_overview.pdf"])
        return RAGSearchService(HybridRetriever(kb, embedder, min_similarity=0.12))

    llm = ScriptedLLM(*llm_outputs)
    scheduling, schedule_repo = make_service()
    admin_repo = InMemoryScheduleAdminRepository(schedule_repo)
    agent = DoctorAvailabilityAgent(ScheduleAdminService(admin_repo, clock=lambda: NOW), scheduling,
                                    StaffScheduleExtractor(llm))
    graph = ChatGraph(MessageRouter(llm), ReceptionistAgent(llm, asyncio.run(search())), None, None, agent)
    app = create_app(Settings(_env_file=None))
    app.state.auth = AuthService(FakeVerifier(), FakeStaff())
    app.state.staff_chat = StaffChatService(graph)
    app.state.admin_repo = admin_repo
    return app


def _post(app, token, message):
    async def run():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/api/v1/ai/staff/chat", json={"message": message},
                                     headers={"Authorization": f"Bearer {token}"})

    return asyncio.run(run())


def test_staff_endpoint_requires_staff() -> None:
    app = _app()
    assert _post(app, "patient", "show schedules").status_code == 403
    assert _post(app, "nobody", "show schedules").status_code == 401


def test_staff_endpoint_preview_and_confirm_across_requests() -> None:
    app = _app(FRIDAY_10_2)
    preview = _post(app, "admin", "Change Dr. Sana's Friday schedule to 10 AM-2 PM").json()
    assert preview["agent"] == "doctor_availability" and preview["pending_change"] is True
    done = _post(app, "admin", "yes").json()
    assert done["outcome"] == "applied" and done["pending_change"] is False
    assert app.state.admin_repo.audit[0]["actor_id"] == str(STAFF["admin"][1])


def test_sessions_are_per_staff_member() -> None:
    app = _app(FRIDAY_10_2, js(intent="other"), "I'm not sure what you mean.")
    _post(app, "admin", "Change Dr. Sana's Friday schedule to 10 AM-2 PM")
    other = _post(app, "reception", "yes").json()  # cannot confirm the admin's pending change
    assert other["outcome"] != "applied"
    assert app.state.admin_repo.audit == []


def test_staff_emergency_wording_is_not_treated_as_patient_emergency() -> None:
    app = _app(js(intent="add_time_off", doctor="Dr. Sana", date="2026-12-09", kind="leave", reason="emergency leave"))
    reply = _post(app, "admin", "Dr. Sana is on emergency leave on Wednesday").json()
    assert reply["agent"] == "doctor_availability" and reply["outcome"] == "preview"


def test_clinic_question_from_staff_goes_to_receptionist() -> None:
    app = _app(js(intent="other"), "We are open Monday to Thursday 9 AM to 8 PM.")
    reply = _post(app, "reception", "What are the clinic's opening hours?").json()
    assert reply["agent"] == "receptionist"
