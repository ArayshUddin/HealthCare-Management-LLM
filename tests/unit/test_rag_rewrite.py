import asyncio

import pytest

from app.ai.llm.errors import LLMRequestFailedError
from app.ai.llm.providers.base import ChatMessage
from app.ai.rag.pipeline import RAGSearchService
from app.ai.rag.retrieval import HybridRetriever
from app.ai.rag.rewrite import (
    QueryRewriter,
    clean_rewrite,
    is_follow_up,
    is_translation_needed,
    upfront_rewrite_reason,
)
from app.ai.rag.schemas import NO_RELEVANT_INFORMATION
from tests.support.llm import ScriptedLLM
from tests.support.rag import ingest_fixtures

HISTORY = [
    ChatMessage(role="user", content="Do you have a cardiology department?"),
    ChatMessage(role="assistant", content="Yes, Dr. Bilal Ahmed is our cardiologist."),
]


# --- deterministic decisions --------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Clinic kitne baje band hota hai?", True),
        ("Appointment cancel kaise karun?", True),
        ("کلینک کب کھلتا ہے؟", True),
        ("What are your opening hours?", False),
        ("Is the band playing at the clinic?", False),  # one ambiguous word is not enough
    ],
)
def test_translation_detection(text: str, expected: bool) -> None:
    assert is_translation_needed(text) is expected


def test_follow_up_detection_requires_history() -> None:
    assert is_follow_up("how much is it?", HISTORY)
    assert is_follow_up("and on Saturday?", HISTORY)
    assert not is_follow_up("how much is it?", [])
    assert not is_follow_up("What is the cardiology consultation fee for adults?", HISTORY)


def test_clear_english_question_needs_no_upfront_rewrite() -> None:
    assert upfront_rewrite_reason("What are your opening hours?", HISTORY) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("clinic closing time", "clinic closing time"),
        ('Query: "cardiology consultation fee"\nextra line', "cardiology consultation fee"),
        ("\n\n  `parking`  ", "parking"),
        ("", None),
        ("the and of", None),  # only stop words: unusable as a search
        ("x" * 500, "x" * 200),
    ],
)
def test_clean_rewrite(raw: str, expected: str | None) -> None:
    assert clean_rewrite(raw) == expected


# --- rewriter -----------------------------------------------------------------

def test_rewriter_uses_fast_profile_and_bounded_history() -> None:
    llm = ScriptedLLM("cardiology consultation fee")
    long_history = [ChatMessage(role="user", content=f"message {i} " + "x" * 1000) for i in range(10)]
    result = asyncio.run(QueryRewriter(llm).rewrite("how much is it?", long_history))

    assert result == "cardiology consultation fee"
    profile, request = llm.calls[0]
    assert profile == "fast"
    assert request.temperature == 0.0
    prompt = request.messages[1].content
    assert "message 9" in prompt and "message 5" not in prompt  # last 4 only
    assert len(prompt) < 4 * 320 + 200  # each history message truncated


def test_rewriter_failure_returns_none() -> None:
    llm = ScriptedLLM(LLMRequestFailedError("fast", ["groq: timeout"]))
    assert asyncio.run(QueryRewriter(llm).rewrite("Clinic kab khulta hai?", [])) is None


# --- pipeline -----------------------------------------------------------------

def _service(llm: ScriptedLLM, *, confident_similarity: float = 0.68) -> RAGSearchService:
    async def build():
        kb, embedder, _ = await ingest_fixtures()
        return HybridRetriever(kb, embedder, min_similarity=0.12)

    return RAGSearchService(
        asyncio.run(build()), QueryRewriter(llm), confident_similarity=confident_similarity
    )


def test_roman_urdu_is_rewritten_before_search() -> None:
    llm = ScriptedLLM("clinic opening hours Friday")
    result = asyncio.run(_service(llm).search("Friday ko clinic kab tak khula hai?"))
    assert len(llm.calls) == 1
    assert result.status == "ok"
    assert result.debug["rewrite_reason"] == "translation"
    assert result.debug["rewritten_query"] == "clinic opening hours Friday"
    assert result.query == "Friday ko clinic kab tak khula hai?"


def test_follow_up_uses_history_in_rewrite() -> None:
    llm = ScriptedLLM("cardiology consultation fee")
    result = asyncio.run(_service(llm).search("how much is it?", HISTORY))
    assert "cardiology department" in llm.calls[0][1].messages[1].content
    assert result.debug["rewrite_reason"] == "follow_up"
    assert any("4,500" in chunk.content for chunk in result.chunks)


def test_confident_match_makes_no_llm_call() -> None:
    llm = ScriptedLLM()
    # Mock-embedder similarities are low, so "confident" is set low for this test.
    result = asyncio.run(
        _service(llm, confident_similarity=0.15).search("What is the late cancellation fee?")
    )
    assert result.status == "ok"
    assert llm.calls == []
    assert result.debug["rewrite_reason"] is None


def test_no_match_triggers_one_rewrite_retry() -> None:
    llm = ScriptedLLM("cardiology consultation fee")
    result = asyncio.run(_service(llm).search("What does seeing a heart specialist set me back?"))
    assert len(llm.calls) == 1
    assert result.debug["rewrite_reason"] == "uncertain_match"
    assert result.status == "ok"


def test_weak_match_is_rewritten_and_rewritten_result_preferred() -> None:
    # The original wording finds *something* weakly; the rewrite finds the fee table.
    llm = ScriptedLLM("cardiology consultation fee")
    result = asyncio.run(_service(llm, confident_similarity=0.99).search("heart doctor fee"))
    assert len(llm.calls) == 1
    assert result.debug["rewritten_query"] == "cardiology consultation fee"
    assert any("4,500" in chunk.content for chunk in result.chunks)


def test_unanswerable_stays_unanswerable_after_rewrite() -> None:
    llm = ScriptedLLM("MRI scan price")
    result = asyncio.run(_service(llm).search("How much is an MRI scan?"))
    assert len(llm.calls) == 1
    assert result.status == NO_RELEVANT_INFORMATION


def test_rewrite_failure_falls_back_to_original_query() -> None:
    llm = ScriptedLLM(LLMRequestFailedError("fast", ["all providers down"]))
    result = asyncio.run(_service(llm).search("Clinic kab khulta hai? Sunday ko?"))
    assert result.debug["rewritten_query"] is None
    assert result.debug["rewrite_reason"] == "translation"
    assert result.query == "Clinic kab khulta hai? Sunday ko?"


def test_service_without_rewriter_never_rewrites() -> None:
    async def build():
        kb, embedder, _ = await ingest_fixtures()
        return RAGSearchService(HybridRetriever(kb, embedder, min_similarity=0.12))

    result = asyncio.run(asyncio.run(build()).search("Clinic kitne baje band hota hai?"))
    assert result.debug["rewritten_query"] is None
