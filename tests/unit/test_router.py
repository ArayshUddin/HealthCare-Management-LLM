import asyncio
import json

import pytest

from app.ai.agents.router import MessageRouter, RoutingDecision, enforce_permissions, rule_route
from app.ai.llm.errors import LLMRequestFailedError
from app.ai.llm.providers.base import ChatMessage
from tests.support.llm import ScriptedLLM


@pytest.mark.parametrize(
    ("message", "agent", "reason"),
    [
        ("I want to book an appointment", "scheduler", "scheduling_keywords"),
        ("Reschedule my appointment to Friday", "scheduler", "scheduling_keywords"),
        ("cancel my booking please", "scheduler", "scheduling_keywords"),
        ("Is Dr. Ahmed available tomorrow?", "scheduler", "scheduling_keywords"),
        ("Kal doctor se milna hai", "scheduler", "scheduling_keywords"),
        ("میری اپوائنٹمنٹ منسوخ کریں", "scheduler", "scheduling_keywords"),
        ("I want to talk to a real person", "handoff", "human_keywords"),
        ("I want to complain about my appointment", "handoff", "human_keywords"),
        ("Kisi staff se baat karwa dein", "handoff", "human_keywords"),
        ("My appointment was cancelled without telling me, this is unacceptable", "handoff", "complaint_keywords"),
        ("I was charged twice for my visit", "handoff", "complaint_keywords"),
        ("What are your opening hours?", "receptionist", "clinic_question"),
        ("How much is the consultation fee?", "receptionist", "clinic_question"),
        ("Is there parking?", "receptionist", "clinic_question"),
        ("Clinic kab khulta hai?", "receptionist", "clinic_question"),
        ("فیس کتنی ہے؟", "receptionist", "clinic_question"),
        ("Hello!", "receptionist", "small_talk"),
        ("shukriya", "receptionist", "small_talk"),
    ],
)
def test_rules_route_clear_messages_without_llm(message: str, agent: str, reason: str) -> None:
    decision = rule_route(message, scheduler_active=False)
    assert decision is not None
    assert (decision.agent, decision.reason_code, decision.source) == (agent, reason, "rule")


@pytest.mark.parametrize(
    "message",
    ["Can I come tomorrow at 5?", "I need a skin doctor", "my child has a fever", "ok so what now"],
)
def test_unclear_messages_are_left_to_the_llm(message: str) -> None:
    assert rule_route(message, scheduler_active=False) is None


def test_active_flow_keeps_scheduler_but_human_request_wins() -> None:
    assert rule_route("2", scheduler_active=True).agent == "scheduler"
    assert rule_route("tomorrow afternoon instead", scheduler_active=True).agent == "scheduler"
    assert rule_route("Is 10am available?", scheduler_active=True).agent == "scheduler"
    assert rule_route("let me speak to someone", scheduler_active=True).agent == "handoff"


def test_clinic_question_mid_booking_goes_to_receptionist_directly() -> None:
    # Regression from the live end-to-end run.
    decision = rule_route("how much is the dentist's fee?", scheduler_active=True)
    assert (decision.agent, decision.reason_code) == ("receptionist", "side_question")


def _route(llm, message="Can I come tomorrow at 5?", **kwargs):
    router = MessageRouter(llm)
    return asyncio.run(router.route(message, role=kwargs.get("role", "patient"), scheduler_active=False,
                                    history=kwargs.get("history", [])))


def test_llm_router_used_only_for_unclear_messages() -> None:
    llm = ScriptedLLM(json.dumps({"agent": "scheduler", "intent": "book visit", "confidence": 0.9,
                                  "reason_code": "time_request"}))
    decision = _route(llm)
    assert decision.agent == "scheduler" and decision.source == "llm" and decision.confidence == 0.9
    assert llm.calls[0][0] == "fast"

    clear = ScriptedLLM()
    assert _route(clear, "What are your opening hours?").source == "rule"
    assert clear.calls == []


def test_llm_router_sees_previous_assistant_message() -> None:
    llm = ScriptedLLM(json.dumps({"agent": "scheduler"}))
    _route(llm, "the afternoon one", history=[ChatMessage(role="assistant", content="1. Wed 10:00 AM 2. Wed 3:00 PM")])
    assert "Wed 3:00 PM" in llm.calls[0][1].messages[-1].content


@pytest.mark.parametrize(
    "output",
    [
        LLMRequestFailedError("fast", ["down"]),
        "not json at all",
        json.dumps({"agent": "astrologer"}),
        json.dumps({"agent": "scheduler", "confidence": 7}),
    ],
)
def test_llm_router_failures_fall_back_to_receptionist(output) -> None:
    decision = _route(ScriptedLLM(output))
    assert decision.agent == "receptionist" and decision.source == "fallback"


def test_patients_can_never_reach_staff_only_agent() -> None:
    llm = ScriptedLLM(json.dumps({"agent": "doctor_availability", "confidence": 1.0}))
    decision = _route(llm, "Change Dr. Ahmed's Friday schedule")
    assert decision.agent == "receptionist" and decision.reason_code == "not_permitted"


def test_enforce_permissions_allows_staff() -> None:
    decision = RoutingDecision(agent="doctor_availability")
    assert enforce_permissions(decision, "staff").agent == "doctor_availability"
    assert enforce_permissions(decision, "patient").agent == "receptionist"
