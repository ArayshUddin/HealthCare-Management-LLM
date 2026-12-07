"""Chat turn handling: ownership, history, conversation memory, handoff offer.

Routing and agent orchestration live in the LangGraph ``ChatGraph``
(``agents/graph.py``). Message content is never logged.

Per-conversation memory (``ai_conversation_state``): the scheduler flow in
progress, the number of consecutive receptionist answers that found nothing,
and whether a staff handoff was just offered. After
``HANDOFF_OFFER_AFTER_FAILURES`` unanswered questions in a row the reply
offers a handoff; a "yes" to the offer creates one.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel

from app.ai.agents.graph import ChatGraph
from app.ai.agents.handoff import offer_text
from app.ai.agents.receptionist.agent import SourceRef
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.conversations.store import AgentState, ConversationRecord, ConversationStore, StoredMessage
from app.ai.handoff.service import HandoffService
from app.ai.language import Language
from app.ai.llm.providers.base import ChatMessage
from app.ai.memory.summarizer import ConversationSummarizer
from app.ai.rag.schemas import NO_RELEVANT_INFORMATION
from app.ai.safety.input_validation import sanitize_message
from app.ai.scheduling.models import Appointment

HANDOFF_OFFER_AFTER_FAILURES = 2
_FAILED_OUTCOMES = {"ungrounded_blocked", "unavailable"}


class ConversationNotFoundError(LookupError):
    """Unknown conversation, or owned by someone else (same error on purpose)."""


class EmptyMessageError(ValueError):
    """Nothing left after removing invisible/control characters."""


class ConversationMeta(BaseModel):
    scheduler: SchedulerState = SchedulerState()
    failed_answers: int = 0
    handoff_offered: bool = False
    # Memory (AI9): messages stored so far, how many of them the summary covers.
    message_count: int = 0
    summary: str | None = None
    summarized_count: int = 0
    summary_attempt_at: int = 0  # message_count at the last attempt (back-off after a rejection)


class ChatTurn(BaseModel):
    conversation_id: UUID
    message_id: UUID
    agent: str
    text: str
    outcome: str
    language: Language
    sources: list[SourceRef] = []
    appointment: Appointment | None = None
    handoff_required: bool = False


def to_chat_history(messages: list[StoredMessage]) -> list[ChatMessage]:
    role_of = {"patient": "user", "ai": "assistant", "staff": "assistant"}
    return [
        ChatMessage(role=role_of[m.sender_type], content=m.content)
        for m in messages
        if m.sender_type in role_of and m.content.strip()
    ]


class ChatService:
    def __init__(
        self,
        store: ConversationStore,
        graph: ChatGraph,
        handoffs: HandoffService | None = None,
        summarizer: ConversationSummarizer | None = None,
        *,
        history_messages: int = 6,
        summary_every: int = 10,
    ) -> None:
        self.store = store
        self._graph = graph
        self._handoffs = handoffs
        self._summarizer = summarizer
        self._history_messages = history_messages
        self._summary_every = summary_every

    async def owned_conversation(self, conversation_id: UUID, patient_id: UUID) -> ConversationRecord:
        conversation = await self.store.get(conversation_id)
        if conversation is None or conversation.owner_id != patient_id:
            raise ConversationNotFoundError(str(conversation_id))
        return conversation

    async def _load_meta(self, conversation_id: UUID) -> ConversationMeta:
        saved = await self.store.get_state(conversation_id)
        return ConversationMeta.model_validate(saved.state) if saved.state else ConversationMeta()

    async def handle(self, patient_id: UUID, message: str, conversation_id: UUID | None) -> ChatTurn:
        message = sanitize_message(message)
        if not message:
            raise EmptyMessageError
        if conversation_id is None:
            conversation = await self.store.create(patient_id, title=message)
        else:
            conversation = await self.owned_conversation(conversation_id, patient_id)

        history = to_chat_history(await self.store.recent_messages(conversation.id, self._history_messages))
        meta = await self._load_meta(conversation.id)
        open_handoff = await self._handoffs.open_handoff(conversation.id) if self._handoffs else None
        await self.store.append(conversation.id, "patient", message)

        result = await self._graph.run(
            message,
            patient_id=patient_id,
            conversation_id=conversation.id,
            history=history,
            scheduler_state=meta.scheduler,
            open_handoff=open_handoff,
            handoff_offered=meta.handoff_offered,
            summary=meta.summary,
        )

        text = result["text"]
        new_meta = self._next_meta(meta, result)
        if new_meta.handoff_offered and not meta.handoff_offered:
            text = f"{text}\n\n{offer_text(result.get('language', 'en'))}"
        stored = await self.store.append(conversation.id, "ai", text)
        new_meta = await self._maybe_summarize(conversation.id, new_meta)
        if new_meta != meta:
            await self.store.save_state(
                conversation.id,
                AgentState(
                    active_agent="scheduler" if new_meta.scheduler.active else None,
                    state=new_meta.model_dump(mode="json"),
                ),
            )
        return ChatTurn(
            conversation_id=conversation.id,
            message_id=stored.id,
            agent=result["agent"],
            text=text,
            outcome=result["outcome"],
            language=result.get("language", "en"),
            sources=result.get("sources") or [],
            appointment=result.get("appointment"),
            handoff_required=bool(result.get("handoff_required")),
        )

    async def _maybe_summarize(self, conversation_id: UUID, meta: ConversationMeta) -> ConversationMeta:
        """Refresh the running summary once ``summary_every`` messages have
        accumulated beyond the verbatim history window."""
        unsummarized = meta.message_count - meta.summarized_count
        if self._summarizer is None or unsummarized < self._history_messages + self._summary_every:
            return meta
        if meta.message_count - meta.summary_attempt_at < self._summary_every:
            return meta  # a recent attempt was rejected: wait before spending another call
        recent = await self.store.recent_messages(conversation_id, unsummarized)
        older = to_chat_history(recent[: max(0, len(recent) - self._history_messages)])
        summary = await self._summarizer.summarize(meta.summary, older)
        attempted = meta.model_copy(update={"summary_attempt_at": meta.message_count})
        if summary is None:  # rejected or unavailable: keep the previous summary
            return attempted
        return attempted.model_copy(update={
            "summary": summary,
            "summarized_count": meta.message_count - self._history_messages,
        })

    def _next_meta(self, meta: ConversationMeta, result: dict) -> ConversationMeta:
        scheduler = result.get("scheduler_state") or SchedulerState()
        failed_answer = result["agent"] == "receptionist" and (
            result["outcome"] in _FAILED_OUTCOMES or result.get("rag_status") == NO_RELEVANT_INFORMATION
        )
        failed = meta.failed_answers + 1 if failed_answer else 0
        offer = (
            self._handoffs is not None
            and failed >= HANDOFF_OFFER_AFTER_FAILURES
            and not result.get("handoff_required")
        )
        return meta.model_copy(update={
            "scheduler": scheduler,
            "failed_answers": 0 if offer else failed,
            "handoff_offered": offer,  # an offer lasts exactly one turn
            "message_count": meta.message_count + 2,  # patient message + reply
        })
