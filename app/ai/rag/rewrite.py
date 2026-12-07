"""Query rewriting for retrieval.

Whether to rewrite is decided deterministically (no LLM call):
  * "translation": Urdu script or Roman Urdu
  * "follow_up":   short message that depends on earlier turns
  * "uncertain_match": a plain query found nothing or only a weak top match
                       (handles paraphrase)
The rewrite itself is one FAST-profile LLM call. Any failure falls back to the
original query, so rewriting can only add recall, never break search.
"""

from __future__ import annotations

import logging
import re
from typing import Literal, Protocol

from app.ai.language import detect_language
from app.ai.llm.errors import LLMProviderError, LLMRequestFailedError
from app.ai.llm.providers.base import ChatCompletionRequest, ChatCompletionResponse, ChatMessage
from app.ai.rag.prompts import QUERY_REWRITE_SYSTEM, query_rewrite_user_prompt
from app.ai.rag.text import keyword_terms, normalize_text

logger = logging.getLogger(__name__)

RewriteReason = Literal["translation", "follow_up", "uncertain_match"]

MAX_MESSAGE_CHARS = 500
MAX_HISTORY_MESSAGES = 4
MAX_HISTORY_CHARS = 300
MAX_QUERY_CHARS = 200

_WORD = re.compile(r"[a-z]+")
_REFERENCE_WORDS = frozenset(
    """
    it its that this those these they them there he she him her same also
    iska uska iski uski ye yeh woh wo wahan
    """.split()
)
_FOLLOW_UP_OPENERS = ("and ", "what about", "how about", "aur ", "or ")
_LABEL_PREFIX = re.compile(r"^(search\s+)?query\s*:\s*", re.IGNORECASE)


class ChatCompleter(Protocol):
    async def complete(
        self, profile_name: str, request: ChatCompletionRequest
    ) -> ChatCompletionResponse: ...


def is_translation_needed(text: str) -> bool:
    return detect_language(text) != "en"


def is_follow_up(text: str, history: list[ChatMessage]) -> bool:
    if not history:
        return False
    lowered = normalize_text(text).lower()
    words = set(_WORD.findall(lowered))
    content_terms = keyword_terms(lowered)
    return (
        len(content_terms) <= 1
        or lowered.startswith(_FOLLOW_UP_OPENERS)
        or (len(content_terms) <= 4 and bool(words & _REFERENCE_WORDS))
    )


def upfront_rewrite_reason(text: str, history: list[ChatMessage]) -> RewriteReason | None:
    if is_translation_needed(text):
        return "translation"
    if is_follow_up(text, history):
        return "follow_up"
    return None


def clean_rewrite(raw: str) -> str | None:
    """First non-empty line, without labels or quotes; None if unusable."""
    for line in raw.splitlines():
        line = _LABEL_PREFIX.sub("", line.strip()).strip().strip("\"'`").strip()
        if line:
            line = normalize_text(line)[:MAX_QUERY_CHARS]
            return line if keyword_terms(line) else None
    return None


class QueryRewriter:
    def __init__(self, llm: ChatCompleter, *, profile: str = "fast", max_output_tokens: int = 128) -> None:
        self._llm = llm
        self._profile = profile
        self._max_output_tokens = max_output_tokens

    async def rewrite(self, message: str, history: list[ChatMessage]) -> str | None:
        recent = [
            (m.role if m.role != "user" else "patient", m.content[:MAX_HISTORY_CHARS])
            for m in history[-MAX_HISTORY_MESSAGES:]
            if m.role in {"user", "assistant"}
        ]
        request = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content=QUERY_REWRITE_SYSTEM),
                ChatMessage(
                    role="user",
                    content=query_rewrite_user_prompt(message[:MAX_MESSAGE_CHARS], recent),
                ),
            ],
            temperature=0.0,
            max_output_tokens=self._max_output_tokens,
        )
        try:
            response = await self._llm.complete(self._profile, request)
        except (LLMRequestFailedError, LLMProviderError) as exc:
            logger.warning("Query rewrite unavailable; using original query: %s", type(exc).__name__)
            return None
        return clean_rewrite(response.content)
