"""LangGraph orchestration: paths, hand-back, limits, recovery, state."""

import asyncio
import json

from app.ai.agents.graph import ChatGraph
from app.ai.agents.receptionist.agent import ReceptionistAgent, ReceptionistReply
from app.ai.agents.router import MessageRouter
from app.ai.agents.scheduler.agent import SchedulerAgent, SchedulerReply
from app.ai.agents.scheduler.extraction import SchedulerExtractor
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.rag.pipeline import RAGSearchService
from app.ai.rag.retrieval import HybridRetriever
from tests.support.llm import ScriptedLLM
from tests.support.rag import ingest_fixtures
from tests.support.scheduling import PATIENT, make_service


def _search() -> RAGSearchService:
    async def build():
        kb, embedder, _ = await ingest_fixtures()
        return RAGSearchService(HybridRetriever(kb, embedder, min_similarity=0.12))

    return asyncio.run(build())


SEARCH = _search()


def _graph(llm: ScriptedLLM, *, scheduler: bool = True) -> ChatGraph:
    service, _ = make_service()
    return ChatGraph(
        MessageRouter(llm),
        ReceptionistAgent(llm, SEARCH),
        SchedulerAgent(service, SchedulerExtractor(llm)) if scheduler else None,
    )


def _run(graph: ChatGraph, message: str, state: SchedulerState | None = None):
    return asyncio.run(graph.run(message, patient_id=PATIENT, history=[], scheduler_state=state or SchedulerState()))


def test_emergency_short_circuits_everything() -> None:
    llm = ScriptedLLM()
    result = _run(_graph(llm), "book an appointment, I can't breathe")
    assert (result["agent"], result["outcome"]) == ("safety", "emergency")
    assert llm.calls == [] and result.get("visited") == []


def test_clinic_question_goes_straight_to_receptionist() -> None:
    llm = ScriptedLLM("Free parking is available for 40 cars.")
    result = _run(_graph(llm), "Is there parking for patients?")
    assert result["agent"] == "receptionist" and result["visited"] == ["receptionist"]
    assert result["decision"].reason_code == "clinic_question"
    assert len(llm.calls) == 1


def test_unclear_message_uses_llm_router_then_scheduler() -> None:
    llm = ScriptedLLM(
        json.dumps({"agent": "scheduler", "intent": "book", "confidence": 0.8, "reason_code": "time_request"}),
        json.dumps({"intent": "book", "doctor": "Cardiology", "date": "2026-12-09"}),
    )
    result = _run(_graph(llm), "Can the heart doctor see me on Wednesday morning?")
    assert result["decision"].source == "llm"
    assert result["agent"] == "scheduler" and result["scheduler_state"].step == "slot"


def test_scheduler_hand_back_reaches_receptionist_once() -> None:
    llm = ScriptedLLM(json.dumps({"intent": "other"}), "Cancellation is free up to 4 hours before.")
    result = _run(_graph(llm), "Can I cancel an appointment for free?")
    assert result["visited"] == ["scheduler", "receptionist"]
    assert result["agent"] == "receptionist"


def test_without_handoff_agent_receptionist_answers_human_requests() -> None:
    llm = ScriptedLLM("Our reception team can help you; please contact reception.")
    result = _run(_graph(llm), "I want to talk to a real person")
    assert result["decision"].reason_code == "handoff_disabled" and result["agent"] == "receptionist"


def test_side_question_mid_flow_keeps_scheduler_state() -> None:
    state = SchedulerState(flow="book", step="slot", doctor_id="doc-cardio")
    llm = ScriptedLLM(json.dumps({"intent": "other"}), "Free parking is available.")
    result = _run(_graph(llm), "is there parking?", state)
    assert result["agent"] == "receptionist"
    assert result["scheduler_state"] == state  # unchanged, flow continues next message


def test_without_scheduler_everything_goes_to_receptionist() -> None:
    llm = ScriptedLLM("You can book from the Appointments page.")
    result = _run(_graph(llm, scheduler=False), "I want to book an appointment")
    assert result["agent"] == "receptionist" and result["decision"].reason_code == "scheduler_disabled"


class _Exploding:
    name = "scheduler"

    async def respond(self, *args, **kwargs):
        raise RuntimeError("boom")


class _Declining:
    name = "scheduler"
    calls = 0

    async def respond(self, message, patient_id, state):
        _Declining.calls += 1
        return SchedulerReply(text="", outcome="not_scheduling", language="en", state=state)


class _ExplodingReceptionist:
    async def respond(self, *args, **kwargs) -> ReceptionistReply:
        raise RuntimeError("boom")


def test_agent_error_becomes_safe_reply_not_crash() -> None:
    graph = ChatGraph(MessageRouter(ScriptedLLM()), ReceptionistAgent(ScriptedLLM(), SEARCH), _Exploding())
    result = _run(graph, "book an appointment")
    assert result["outcome"] == "unavailable" and "can't answer right now" in result["text"]

    graph = ChatGraph(MessageRouter(ScriptedLLM()), _ExplodingReceptionist(), None)
    result = _run(graph, "Is there parking?")
    assert result["outcome"] == "unavailable"


def test_at_most_two_agent_steps_per_message() -> None:
    llm = ScriptedLLM("Answer.")
    graph = ChatGraph(MessageRouter(llm), ReceptionistAgent(llm, SEARCH), _Declining())
    result = _run(graph, "book an appointment")
    assert result["visited"] == ["scheduler", "receptionist"]
    assert _Declining.calls == 1
