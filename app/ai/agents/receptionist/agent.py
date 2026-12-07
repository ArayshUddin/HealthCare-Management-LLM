"""Receptionist agent.

Per message: deterministic emergency check -> document search (with rewrite)
-> doctor directory when relevant -> ONE balanced-profile LLM call ->
numeric grounding check. No tool-calling loop: the inputs a receptionist
answer needs are always the same, so they are fetched up front, which is
cheaper and more predictable than letting the model choose tools.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel

from app.ai.clinic.doctors import DoctorDirectory, format_doctor_directory, is_doctor_question
from app.ai.language import Language, detect_language
from app.ai.llm.errors import LLMProviderError, LLMRequestFailedError
from app.ai.llm.providers.base import ChatCompletionRequest, ChatMessage
from app.ai.agents.receptionist.prompts import (
    DEFAULT_EMERGENCY_REPLY,
    NO_INFORMATION_REPLY,
    RECEPTIONIST_PROMPT_VERSION,
    RECEPTIONIST_SYSTEM,
    REPLY_LANGUAGE_INSTRUCTION,
    UNAVAILABLE_REPLY,
)
from app.ai.rag.pipeline import RAGSearchService
from app.ai.rag.rewrite import ChatCompleter
from app.ai.rag.schemas import RetrievedChunk
from app.ai.safety.emergency import is_emergency
from app.ai.safety.output_validation import BlockReason, check_reply
from app.ai.safety.replies import MEDICAL_ADVICE_REPLY, OUT_OF_SCOPE_REPLY

logger = logging.getLogger(__name__)

Outcome = Literal["answered", "emergency", "ungrounded_blocked", "safety_blocked", "unavailable"]

MAX_HISTORY_CHARS = 600
MAX_REPLY_CHARS = 2000


class SourceRef(BaseModel):
    document_name: str
    heading: str | None = None


class ReceptionistReply(BaseModel):
    text: str
    outcome: Outcome
    language: Language
    sources: list[SourceRef] = []
    used_doctor_directory: bool = False
    rag_status: str | None = None
    block_reason: BlockReason | None = None  # internal only; never shown to patients
    prompt_version: str = RECEPTIONIST_PROMPT_VERSION


def _escape(text: str) -> str:
    # Keep retrieved text from closing our data tags.
    return text.replace("<", "‹").replace(">", "›")


# Context budget (characters, ~4 chars per token): bounds prompt size per turn.
MAX_DOCUMENT_CHARS = 5000
MAX_DIRECTORY_CHARS = 3000
MAX_SUMMARY_CHARS = 700


def _documents_block(chunks: list[RetrievedChunk]) -> tuple[str, list[RetrievedChunk]]:
    """Chunks are best-first; lower-ranked ones are dropped once the budget is
    spent. Returns the block and the chunks actually included."""
    if not chunks:
        return "<clinic_documents>\n(no relevant documents found)\n</clinic_documents>", []
    parts, used, total = [], [], 0
    for chunk in chunks:
        title = f"{chunk.document_name}" + (f" > {chunk.heading}" if chunk.heading else "")
        part = f"[{len(parts) + 1}] {_escape(title)}\n{_escape(chunk.content)}"
        if parts and total + len(part) > MAX_DOCUMENT_CHARS:
            break
        parts.append(part[:MAX_DOCUMENT_CHARS])
        used.append(chunk)
        total += len(part)
    return "<clinic_documents>\n" + "\n\n".join(parts) + "\n</clinic_documents>", used


class ReceptionistAgent:
    name = "receptionist"

    def __init__(
        self,
        llm: ChatCompleter,
        search: RAGSearchService,
        doctors: DoctorDirectory | None = None,
        *,
        clinic_name: str = "the clinic",
        emergency_reply: str = DEFAULT_EMERGENCY_REPLY,
        profile: str = "balanced",
        max_output_tokens: int = 400,
        history_messages: int = 6,
    ) -> None:
        self._llm = llm
        self._search = search
        self._doctors = doctors
        self._system = RECEPTIONIST_SYSTEM.format(clinic_name=clinic_name)
        self._emergency_reply = emergency_reply
        self._profile = profile
        self._max_output_tokens = max_output_tokens
        self._history_messages = history_messages

    async def respond(
        self, message: str, history: list[ChatMessage], summary: str | None = None
    ) -> ReceptionistReply:
        language = detect_language(message)
        if is_emergency(message):
            return ReceptionistReply(text=self._emergency_reply, outcome="emergency", language=language)

        recent = history[-self._history_messages :]
        retrieval = await self._search.search(message, recent)

        directory_text = ""
        if self._doctors is not None:
            doctors = await self._doctors.list_active()
            rewritten = retrieval.debug.get("rewritten_query") or ""
            if doctors and is_doctor_question(f"{message} {rewritten}", doctors):
                directory_text = format_doctor_directory(doctors)

        context, used_chunks = _documents_block(retrieval.chunks)
        if directory_text:
            context += (f"\n\n<doctor_directory source=\"clinic database\">\n"
                        f"{_escape(directory_text[:MAX_DIRECTORY_CHARS])}\n</doctor_directory>")
        if summary:
            context = (f"<conversation_summary>\n{_escape(summary[:MAX_SUMMARY_CHARS])}\n"
                       f"</conversation_summary>\n\n{context}")

        messages = [ChatMessage(role="system", content=self._system)]
        messages += [
            ChatMessage(role=m.role, content=m.content[:MAX_HISTORY_CHARS])
            for m in recent
            if m.role in {"user", "assistant"}
        ]
        messages.append(
            ChatMessage(
                role="user",
                content=f"{context}\n\nPatient message:\n{message}\n\n({REPLY_LANGUAGE_INSTRUCTION[language]})",
            )
        )

        sources = [SourceRef(document_name=c.document_name, heading=c.heading) for c in used_chunks]
        base = dict(
            language=language,
            sources=sources,
            used_doctor_directory=bool(directory_text),
            rag_status=retrieval.status,
        )

        try:
            response = await self._llm.complete(
                self._profile,
                ChatCompletionRequest(messages=messages, max_output_tokens=self._max_output_tokens),
            )
        except (LLMRequestFailedError, LLMProviderError) as exc:
            logger.warning("Receptionist LLM unavailable: %s", type(exc).__name__)
            return ReceptionistReply(text=UNAVAILABLE_REPLY[language], outcome="unavailable", **base)

        text = response.content.strip()[:MAX_REPLY_CHARS]
        if not text:
            return ReceptionistReply(text=UNAVAILABLE_REPLY[language], outcome="unavailable", **base)
        # Evidence: retrieved data, the system prompt (emergency number), the
        # patient's message and recent turns (earlier replies passed this check).
        evidence = [context, self._system, message, *(m.content for m in recent)]
        verdict = check_reply(text, evidence)
        if not verdict.ok:
            logger.warning("Receptionist reply blocked: %s", verdict.reason)
            if verdict.reason in {"ungrounded_number", "ungrounded_email"}:
                # Never send a fee, time, number or address the data does not contain.
                return ReceptionistReply(text=NO_INFORMATION_REPLY[language], outcome="ungrounded_blocked",
                                         block_reason=verdict.reason, **base)
            safe = MEDICAL_ADVICE_REPLY if verdict.reason == "medical_advice" else OUT_OF_SCOPE_REPLY
            return ReceptionistReply(text=safe[language], outcome="safety_blocked",
                                     block_reason=verdict.reason, **base)
        return ReceptionistReply(text=text, outcome="answered", **base)
