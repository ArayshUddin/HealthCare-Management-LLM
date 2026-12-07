"""Chat endpoints: patient auth, ownership, routing, persistence."""

import asyncio
import json
import uuid

from httpx import ASGITransport, AsyncClient, Response

from app.ai.agents.graph import ChatGraph
from app.ai.agents.receptionist.agent import ReceptionistAgent
from app.ai.agents.router import MessageRouter
from app.ai.agents.scheduler.agent import SchedulerAgent
from app.ai.agents.scheduler.extraction import SchedulerExtractor
from app.ai.conversations.store import InMemoryConversationStore
from app.ai.rag.pipeline import RAGSearchService
from app.ai.rag.retrieval import HybridRetriever
from app.ai.services.chat_service import ChatService
from app.core.auth import AuthError, AuthService, StaffMember
from app.core.config import Settings
from app.main import create_app
from tests.support.llm import ScriptedLLM
from tests.support.rag import ingest_fixtures
from tests.support.scheduling import PATIENT, make_service

USER_A, USER_B, STAFF_USER, STRANGER = (uuid.uuid4() for _ in range(4))
PATIENT_B = uuid.uuid4()
TOKENS = {"a": USER_A, "b": USER_B, "staff": STAFF_USER, "stranger": STRANGER}
PATIENTS = {USER_A: PATIENT, USER_B: PATIENT_B}


class FakeVerifier:
    async def verify(self, token):
        if token not in TOKENS:
            raise AuthError("Invalid or expired access token.")
        return TOKENS[token]

    async def aclose(self):
        return None


class FakeStaff:
    async def get(self, user_id):
        return StaffMember(user_id=STAFF_USER, role="receptionist", active=True) if user_id == STAFF_USER else None


class FakePatients:
    async def patient_id_for(self, user_id):
        return PATIENTS.get(user_id)


def _app(*replies: str, **settings):
    app = create_app(Settings(_env_file=None, **settings))
    app.state.auth = AuthService(FakeVerifier(), FakeStaff(), FakePatients())

    async def build():
        kb, embedder, _ = await ingest_fixtures()
        return RAGSearchService(HybridRetriever(kb, embedder, min_similarity=0.12))

    llm = ScriptedLLM(*replies)
    scheduling, repo = make_service()
    graph = ChatGraph(
        MessageRouter(llm),
        ReceptionistAgent(llm, asyncio.run(build())),
        SchedulerAgent(scheduling, SchedulerExtractor(llm)),
    )
    app.state.chat = ChatService(InMemoryConversationStore(), graph)
    app.state.llm, app.state.repo = llm, repo
    return app


def _call(app, method: str, path: str, token: str | None = None, **kwargs) -> Response:
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    async def run() -> Response:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.request(method, f"/api/v1{path}", headers=headers, **kwargs)

    return asyncio.run(run())


def _chat(app, token: str, message: str, conversation_id: str | None = None) -> Response:
    return _call(app, "POST", "/ai/chat", token, json={"message": message, "conversation_id": conversation_id})


# --- auth ----------------------------------------------------------------------

def test_chat_requires_authentication() -> None:
    app = _app()
    assert _call(app, "POST", "/ai/chat", json={"message": "hi"}).status_code == 401
    assert _chat(app, "forged", "hi").status_code == 401


def test_only_users_linked_to_a_patient_can_chat() -> None:
    app = _app()
    assert _chat(app, "stranger", "hi").status_code == 403
    assert _chat(app, "staff", "hi").status_code == 403  # staff tools are separate (AI8)


def test_message_validation() -> None:
    app = _app()
    for body in ({"message": ""}, {"message": "x" * 1001}, {"message": "   "}, {"message": "​​\x00"}):
        assert _call(app, "POST", "/ai/chat", "a", json=body).status_code == 422


def test_per_patient_chat_rate_limit() -> None:
    app = _app("Free parking.", "Free parking.", chat_limit_per_minute=2)
    assert _chat(app, "a", "Is there parking?").status_code == 200
    assert _chat(app, "a", "Is there parking?").status_code == 200
    limited = _chat(app, "a", "Is there parking?")
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    assert len(app.state.llm.calls) == 2  # the limited request cost nothing


def test_ip_limit_applies_before_token_verification() -> None:
    app = _app(ip_limit_per_minute=3)
    calls = []
    original = FakeVerifier.verify

    async def counting(self, token):
        calls.append(token)
        return await original(self, token)

    app.state.auth.verifier.verify = counting.__get__(app.state.auth.verifier)
    statuses = [_chat(app, "forged", "hi").status_code for _ in range(5)]
    assert statuses == [401, 401, 401, 429, 429]
    assert len(calls) == 3  # Supabase Auth would not be called for limited requests


def test_chat_not_configured_is_503() -> None:
    app = create_app(Settings(_env_file=None))
    app.state.auth = AuthService(FakeVerifier(), FakeStaff(), FakePatients())
    app.state.chat = None
    assert _chat(app, "a", "hi").status_code == 503


# --- receptionist path ------------------------------------------------------------

def test_clinic_question_goes_to_receptionist_without_scheduler_call() -> None:
    app = _app("Free parking is available for 40 cars.")
    body = _chat(app, "a", "Is there parking for patients?").json()
    assert body["agent"] == "receptionist" and body["outcome"] == "answered"
    assert body["sources"] and "similarity" not in json.dumps(body)
    assert len(app.state.llm.calls) == 1


def test_conversation_continues_with_history_and_is_owner_only() -> None:
    app = _app("Free parking is available for 40 cars.", "The pharmacy is on the ground floor.")
    first = _chat(app, "a", "Is there parking for patients?").json()
    cid = first["conversation_id"]
    second = _chat(app, "a", "Is there a pharmacy on site?", cid).json()
    assert second["conversation_id"] == cid
    assert "Free parking is available for 40 cars." in [m.content for m in app.state.llm.calls[1][1].messages]

    detail = _call(app, "GET", f"/ai/conversations/{cid}", "a").json()
    assert [m["sender_type"] for m in detail["messages"]] == ["patient", "ai", "patient", "ai"]
    assert detail["status"] == "open"
    assert len(_call(app, "GET", "/ai/conversations", "a").json()) == 1

    assert _call(app, "GET", f"/ai/conversations/{cid}", "b").status_code == 404
    assert _chat(app, "b", "hi", cid).status_code == 404
    assert _call(app, "GET", "/ai/conversations", "b").json() == []
    assert len(app.state.llm.calls) == 2


def test_unknown_conversation_is_404() -> None:
    assert _chat(_app(), "a", "hi", str(uuid.uuid4())).status_code == 404


def test_emergency_is_answered_before_routing() -> None:
    app = _app()
    body = _chat(app, "a", "I want to book an appointment, my father has chest pain").json()
    assert body["agent"] == "safety" and body["outcome"] == "emergency" and "1122" in body["response"]
    assert app.state.llm.calls == []


# --- scheduler path ----------------------------------------------------------------

def test_booking_across_requests_persists_state_and_returns_appointment() -> None:
    app = _app(json.dumps({"intent": "book", "doctor": "Cardiology", "date": "2026-12-09"}))
    first = _chat(app, "a", "I want to book an appointment with a cardiologist on Wednesday").json()
    assert first["agent"] == "scheduler" and "1. Wed 9 Dec, 9:00 AM" in first["response"]
    cid = first["conversation_id"]

    assert _chat(app, "a", "1", cid).json()["agent"] == "scheduler"  # flow continues, no keywords needed
    _chat(app, "a", "Check-up", cid)
    done = _chat(app, "a", "yes", cid).json()

    assert done["outcome"] == "booked"
    assert done["appointment"]["reference"] in done["response"]
    assert done["appointment"]["doctor_name"] == "Dr. Sana Iqbal"
    assert [a.patient_id for a in app.state.repo.appointments.values()] == [PATIENT]
    assert len(app.state.llm.calls) == 1


def test_scheduler_declines_policy_question_and_receptionist_answers() -> None:
    app = _app(json.dumps({"intent": "other"}), "Cancellations are free up to 4 hours before.")
    body = _chat(app, "a", "Can I cancel an appointment for free?").json()
    assert body["agent"] == "receptionist"
    assert body["response"] == "Cancellations are free up to 4 hours before."


def test_side_question_mid_booking_then_continue() -> None:
    app = _app(
        json.dumps({"intent": "book", "doctor": "Cardiology", "date": "2026-12-09"}),
        json.dumps({"intent": "other"}),
        "Free parking is available for 40 cars.",
    )
    cid = _chat(app, "a", "book a cardiologist on Wednesday").json()["conversation_id"]
    side = _chat(app, "a", "is there parking for patients?", cid).json()
    assert side["agent"] == "receptionist"
    back = _chat(app, "a", "2", cid).json()
    assert back["agent"] == "scheduler" and back["response"].startswith("In a few words")
