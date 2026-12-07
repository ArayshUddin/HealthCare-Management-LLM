"""LangGraph orchestration of one chat turn.

    START -> safety --(emergency / staff handling / refused)--> END
               |
               v
             route --> scheduler --(declined)--> receptionist --> END
               |           \--(handled)-----------------------> END
               |--> handoff ----------------------------------> END
               \--> receptionist --> END

* safety runs first on every message, no LLM call, in this order:
  emergency -> fixed emergency reply; an open handoff -> the AI steps back
  (fixed "added for staff" note, no LLM answer competing with a human);
  prompt-injection attempt -> fixed reply; medical-advice request (unless it
  is a booking) -> fixed refusal that offers booking.
* route: rules first, FAST model only for unclear messages (router.py);
  permissions are enforced in code after routing.
* handoff creates a verified handoff (agents/handoff.py) and reports only
  what the database confirmed.
* At most MAX_AGENT_STEPS agent nodes run per message; LangGraph's recursion
  limit is a second hard stop. An unexpected error in an agent node becomes a
  safe "temporarily unavailable" reply instead of a crash.
* Workflow state (a booking in progress) comes in and goes out through the
  graph state; the chat service persists it (ai_conversation_state).
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from app.ai.agents.doctor_availability.agent import DoctorAvailabilityAgent, StaffScheduleState
from app.ai.agents.handoff import HandoffAgent, awaiting_text
from app.ai.agents.receptionist.agent import ReceptionistAgent
from app.ai.agents.receptionist.prompts import DEFAULT_EMERGENCY_REPLY, UNAVAILABLE_REPLY
from app.ai.agents.router import (
    MessageRouter,
    RoutingDecision,
    UserRole,
    enforce_permissions,
    wants_scheduling,
)
from app.ai.schedule_admin.models import Actor
from app.ai.agents.scheduler.agent import SchedulerAgent
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.handoff.models import Handoff, HandoffKind
from app.ai.language import Language, detect_language
from app.ai.llm.providers.base import ChatMessage
from app.ai.safety.emergency import is_emergency
from app.ai.safety.medical import is_medical_advice_request
from app.ai.safety.prompt_injection import looks_like_injection
from app.ai.safety.replies import MEDICAL_ADVICE_REPLY, OUT_OF_SCOPE_REPLY

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 2
RECURSION_LIMIT = 10

_HANDOFF_KIND: dict[str, HandoffKind] = {
    "complaint_keywords": "complaint",
    "accepted_offer": "repeated_failure",
}


class TurnState(TypedDict, total=False):
    # inputs
    message: str
    patient_id: UUID
    conversation_id: UUID | None
    role: UserRole
    history: list[ChatMessage]
    scheduler_state: SchedulerState
    open_handoff: Handoff | None
    handoff_offered: bool
    actor: Actor | None  # staff only
    staff_state: StaffScheduleState
    summary: str | None  # running summary of older messages (memory/summarizer.py)
    # working
    language: Language
    decision: RoutingDecision
    visited: list[str]
    # outputs
    agent: str
    text: str
    outcome: str
    sources: list
    appointment: Any
    rag_status: str | None
    handoff_required: bool


def _unavailable(state: TurnState, agent: str) -> dict:
    return {
        "agent": agent,
        "text": UNAVAILABLE_REPLY[state.get("language", "en")],
        "outcome": "unavailable",
    }


class ChatGraph:
    def __init__(
        self,
        router: MessageRouter,
        receptionist: ReceptionistAgent,
        scheduler: SchedulerAgent | None = None,
        handoff: HandoffAgent | None = None,
        doctor_availability: DoctorAvailabilityAgent | None = None,
        *,
        emergency_reply: str = DEFAULT_EMERGENCY_REPLY,
    ) -> None:
        self._router = router
        self._receptionist = receptionist
        self._scheduler = scheduler
        self._handoff = handoff
        self._doctor_availability = doctor_availability
        self._emergency_reply = emergency_reply
        self._app = self._build()

    # ------------------------------------------------------------------ nodes
    async def _safety(self, state: TurnState) -> dict:
        """Deterministic checks before any routing or LLM call, in priority order."""
        message = state["message"]
        language = detect_language(message)
        if state.get("role") == "staff":
            # Patient-oriented checks do not apply to staff ("Dr. X is on emergency
            # leave" is not an emergency); injection attempts are still refused.
            if looks_like_injection(message):
                return {"language": language, "agent": "safety", "text": OUT_OF_SCOPE_REPLY["en"],
                        "outcome": "injection_refused"}
            return {"language": language}
        if is_emergency(message):
            return {"language": language, "agent": "safety", "text": self._emergency_reply, "outcome": "emergency"}
        open_handoff = state.get("open_handoff")
        if open_handoff is not None and open_handoff.open:
            # Staff own this conversation now: no AI answer competing with a human.
            return {"language": language, "agent": "handoff", "text": awaiting_text(open_handoff, language),
                    "outcome": "awaiting_staff", "handoff_required": True}
        if looks_like_injection(message):
            return {"language": language, "agent": "safety", "text": OUT_OF_SCOPE_REPLY[language],
                    "outcome": "injection_refused"}
        # Symptoms mentioned while booking are fine ("rash, book me a dermatologist");
        # asking which medicine / dose / what a symptom means is refused.
        if is_medical_advice_request(message) and not wants_scheduling(message):
            return {"language": language, "agent": "safety", "text": MEDICAL_ADVICE_REPLY[language],
                    "outcome": "medical_advice_refused"}
        return {"language": language}

    async def _route(self, state: TurnState) -> dict:
        if state.get("role") == "staff":
            # Staff chat: schedule tools first; anything else goes to the receptionist.
            agent = "doctor_availability" if self._doctor_availability is not None else "receptionist"
            decision = enforce_permissions(
                RoutingDecision(agent=agent, intent="staff_request", reason_code="staff_chat"), "staff"
            )
            return {"decision": decision}
        scheduler_state = state.get("scheduler_state") or SchedulerState()
        decision = await self._router.route(
            state["message"],
            role=state.get("role", "patient"),
            scheduler_active=self._scheduler is not None and scheduler_state.active,
            history=state.get("history", []),
            handoff_offered=state.get("handoff_offered", False),
        )
        if decision.agent == "scheduler" and self._scheduler is None:
            decision = decision.model_copy(update={"agent": "receptionist", "reason_code": "scheduler_disabled"})
        if decision.agent == "handoff" and (self._handoff is None or state.get("conversation_id") is None):
            decision = decision.model_copy(update={"agent": "receptionist", "reason_code": "handoff_disabled"})
        logger.info("route agent=%s reason=%s source=%s", decision.agent, decision.reason_code, decision.source)
        return {"decision": decision}

    async def _run_scheduler(self, state: TurnState) -> dict:
        visited = [*state.get("visited", []), "scheduler"]
        try:
            reply = await self._scheduler.respond(
                state["message"], state["patient_id"], state.get("scheduler_state") or SchedulerState()
            )
        except Exception:
            logger.exception("Scheduler node failed")
            return {**_unavailable(state, "scheduler"), "visited": visited}
        if reply.outcome == "not_scheduling":
            # Hand back; keep any flow in progress for the next message.
            return {"visited": visited}
        return {
            "visited": visited,
            "agent": "scheduler",
            "text": reply.text,
            "outcome": reply.outcome,
            "language": reply.language,
            "scheduler_state": reply.state,
            "appointment": reply.appointment,
        }

    async def _run_doctor_availability(self, state: TurnState) -> dict:
        visited = [*state.get("visited", []), "doctor_availability"]
        try:
            reply = await self._doctor_availability.respond(
                state["message"], state["actor"], state.get("staff_state") or StaffScheduleState()
            )
        except Exception:
            logger.exception("Doctor availability node failed")
            return {**_unavailable(state, "doctor_availability"), "visited": visited}
        if reply.outcome == "not_schedule":
            return {"visited": visited}  # the receptionist answers; pending state is kept
        return {"visited": visited, "agent": "doctor_availability", "text": reply.text,
                "outcome": reply.outcome, "staff_state": reply.state}

    async def _run_handoff(self, state: TurnState) -> dict:
        visited = [*state.get("visited", []), "handoff"]
        kind = _HANDOFF_KIND.get(state["decision"].reason_code, "human_request")
        try:
            reply = await self._handoff.respond(
                state["message"],
                conversation_id=state["conversation_id"],
                patient_id=state["patient_id"],
                kind=kind,
                history=state.get("history", []),
                language=state.get("language", "en"),
            )
        except Exception:
            logger.exception("Handoff node failed")
            return {**_unavailable(state, "handoff"), "visited": visited}
        return {
            "visited": visited,
            "agent": "handoff",
            "text": reply.text,
            "outcome": reply.outcome,
            "handoff_required": reply.handoff_required,
        }

    async def _run_receptionist(self, state: TurnState) -> dict:
        visited = [*state.get("visited", []), "receptionist"]
        try:
            reply = await self._receptionist.respond(
                state["message"], state.get("history", []), summary=state.get("summary")
            )
        except Exception:
            logger.exception("Receptionist node failed")
            return {**_unavailable(state, "receptionist"), "visited": visited}
        return {
            "visited": visited,
            "agent": "receptionist",
            "text": reply.text,
            "outcome": reply.outcome,
            "language": reply.language,
            "sources": reply.sources,
            "rag_status": reply.rag_status,
        }

    # ------------------------------------------------------------------ edges
    @staticmethod
    def _after_safety(state: TurnState) -> str:
        return END if state.get("text") is not None else "route"

    @staticmethod
    def _after_route(state: TurnState) -> str:
        return {"scheduler": "scheduler", "handoff": "handoff", "doctor_availability": "doctor_availability"}.get(
            state["decision"].agent, "receptionist"
        )

    @staticmethod
    def _after_scheduler(state: TurnState) -> str:
        if state.get("text") is not None or len(state.get("visited", [])) >= MAX_AGENT_STEPS:
            return END
        return "receptionist"

    def _build(self):
        graph = StateGraph(TurnState)
        graph.add_node("safety", self._safety)
        graph.add_node("route", self._route)
        graph.add_node("scheduler", self._run_scheduler)
        graph.add_node("handoff", self._run_handoff)
        graph.add_node("doctor_availability", self._run_doctor_availability)
        graph.add_node("receptionist", self._run_receptionist)
        graph.add_edge(START, "safety")
        graph.add_conditional_edges("safety", self._after_safety, ["route", END])
        graph.add_conditional_edges(
            "route", self._after_route, ["scheduler", "handoff", "doctor_availability", "receptionist"]
        )
        graph.add_conditional_edges("scheduler", self._after_scheduler, ["receptionist", END])
        graph.add_conditional_edges("doctor_availability", self._after_scheduler, ["receptionist", END])
        graph.add_edge("handoff", END)
        graph.add_edge("receptionist", END)
        return graph.compile()

    # ------------------------------------------------------------------- run
    async def run(
        self,
        message: str,
        *,
        patient_id: UUID,
        history: list[ChatMessage],
        scheduler_state: SchedulerState,
        role: UserRole = "patient",
        conversation_id: UUID | None = None,
        open_handoff: Handoff | None = None,
        handoff_offered: bool = False,
        actor: Actor | None = None,
        staff_state: StaffScheduleState | None = None,
        summary: str | None = None,
    ) -> TurnState:
        result: TurnState = await self._app.ainvoke(
            {
                "message": message,
                "patient_id": patient_id,
                "conversation_id": conversation_id,
                "role": role,
                "history": history,
                "scheduler_state": scheduler_state,
                "open_handoff": open_handoff,
                "handoff_offered": handoff_offered,
                "actor": actor,
                "staff_state": staff_state or StaffScheduleState(),
                "summary": summary,
                "visited": [],
            },
            config={"recursion_limit": RECURSION_LIMIT},
        )
        if result.get("text") is None:  # defensive: every path should have replied
            logger.error("Chat graph ended without a reply")
            result.update(_unavailable(result, "receptionist"))
        return result
