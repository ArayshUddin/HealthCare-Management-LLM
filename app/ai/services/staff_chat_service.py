"""Staff chat: schedule tools (doctor availability agent) plus clinic Q&A.

Staff are identified by the verified token; their role is read from the
``staff`` table and re-checked by the schedule service at apply time.

Session state (a pending change, a short history) is kept in memory per
staff member for ``SESSION_TTL_SECONDS``: staff conversations cannot be stored
in ``conversations`` (keyed by patient). A restart only means a pending change
must be requested again. Message content is never logged.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

from pydantic import BaseModel

from app.ai.agents.doctor_availability.agent import StaffScheduleState
from app.ai.agents.graph import ChatGraph
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.llm.providers.base import ChatMessage
from app.ai.safety.input_validation import sanitize_message
from app.ai.schedule_admin.models import Actor
from app.ai.services.chat_service import EmptyMessageError

SESSION_TTL_SECONDS = 15 * 60
HISTORY_MESSAGES = 6
MAX_SESSIONS = 2_000


@dataclass
class _Session:
    expires: float
    state: StaffScheduleState = field(default_factory=StaffScheduleState)
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_MESSAGES))


class StaffTurn(BaseModel):
    text: str
    agent: str
    outcome: str
    pending_change: bool


class StaffChatService:
    def __init__(self, graph: ChatGraph, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._graph = graph
        self._clock = clock
        self._sessions: dict[UUID, _Session] = {}

    def _session(self, staff_id: UUID) -> _Session:
        now = self._clock()
        session = self._sessions.get(staff_id)
        if session is None or session.expires <= now:
            if len(self._sessions) >= MAX_SESSIONS:
                self._sessions = {k: v for k, v in self._sessions.items() if v.expires > now}
            session = _Session(expires=now + SESSION_TTL_SECONDS)
            self._sessions[staff_id] = session
        session.expires = now + SESSION_TTL_SECONDS
        return session

    async def handle(self, actor: Actor, message: str) -> StaffTurn:
        message = sanitize_message(message)
        if not message:
            raise EmptyMessageError
        session = self._session(actor.staff_id)
        result = await self._graph.run(
            message,
            patient_id=uuid.UUID(int=0),  # not used for staff turns
            history=list(session.history),
            scheduler_state=SchedulerState(),
            role="staff",
            actor=actor,
            staff_state=session.state,
        )
        session.state = result.get("staff_state") or StaffScheduleState()
        session.history.append(ChatMessage(role="user", content=message))
        session.history.append(ChatMessage(role="assistant", content=result["text"]))
        return StaffTurn(text=result["text"], agent=result["agent"], outcome=result["outcome"],
                         pending_change=session.state.pending is not None)
