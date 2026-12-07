"""LIVE memory & restart test, ROLLED BACK.

A temporary test patient has a real conversation (real models, real clinic
documents, real doctors) long enough for the real summarizer to run; then a
brand-new ChatService ("after a restart") continues a booking in progress from
Postgres. Skipped unless RUN_LIVE_TESTS=1.

    $env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_memory_live.py -s
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import psycopg
import pytest

from app.ai.agents.graph import ChatGraph
from app.ai.agents.receptionist.agent import ReceptionistAgent
from app.ai.agents.router import MessageRouter
from app.ai.agents.scheduler.agent import SchedulerAgent
from app.ai.agents.scheduler.extraction import SchedulerExtractor
from app.ai.conversations.pg_store import PostgresConversationStore
from app.ai.llm.factory import create_llm_provider_manager
from app.ai.memory.summarizer import ConversationSummarizer
from app.ai.rag.factory import create_db_pool, create_rag_components
from app.ai.scheduling.pg_repository import PostgresScheduleRepository
from app.ai.scheduling.service import SchedulingService
from app.ai.services.chat_service import ChatService
from app.core.config import Settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="live test: set RUN_LIVE_TESTS=1"
)
MIGRATION_002 = Path(__file__).resolve().parents[2] / "migrations" / "002_ai_conversation_state.sql"


def test_live_memory_and_restart_rolled_back() -> None:
    settings = Settings()
    url = settings.supabase_db_url.get_secret_value()
    if not url:
        pytest.skip("SUPABASE_DB_URL is not configured")
    conn = psycopg.connect(url, connect_timeout=15)
    pool = create_db_pool(settings)
    llm = create_llm_provider_manager(settings)
    rag = create_rag_components(settings, llm, pool)
    try:
        conn.execute(MIGRATION_002.read_text(encoding="utf-8"))  # no-op once applied
        patient = conn.execute(
            "insert into public.patients (full_name, phone) values ('[live-test] memory', %s) returning id",
            (f"+920000{uuid.uuid4().int % 10**6:06d}",),
        ).fetchone()[0]
        in_txn = lambda: nullcontext(conn)  # noqa: E731

        def make_service() -> ChatService:  # a fresh instance = a fresh process
            scheduling = SchedulingService(PostgresScheduleRepository(in_txn), lead_time=timedelta(hours=2))
            graph = ChatGraph(MessageRouter(llm), ReceptionistAgent(llm, rag.search, history_messages=4),
                              SchedulerAgent(scheduling, SchedulerExtractor(llm)))
            return ChatService(PostgresConversationStore(in_txn), graph, None, ConversationSummarizer(llm),
                               history_messages=4, summary_every=4)

        async def run():
            first = make_service()
            turns = []
            cid = None
            for message in ["What are your opening hours?", "Are you open on Sundays?",
                            "Do you accept Jubilee insurance?", "What should I bring to my appointment?",
                            "I want to book an appointment with the dentist next Saturday"]:
                turn = await first.handle(patient, message, cid)
                cid = turn.conversation_id
                turns.append((message, turn))
            state_before = (await first.store.get_state(cid)).state

            restarted = make_service()
            for message in ["1", "toothache", "yes"]:
                turns.append((message, await restarted.handle(patient, message, cid)))
            await rag.aclose()
            await llm.aclose()
            return cid, turns, state_before

        cid, turns, state_before = asyncio.run(run())
        for message, turn in turns:
            print(f"\n> {message}\n  [{turn.agent}/{turn.outcome}] {turn.text[:200]}")
        print(f"\nsummary stored: {state_before.get('summary')!r}")

        assert state_before.get("summary"), "summarizer should have produced a validated summary"
        assert state_before["scheduler"]["flow"] == "book", "booking in progress before the restart"
        assert turns[-1][1].outcome == "booked", "booking completed after the restart"
        booked = conn.execute(
            "select count(*) from public.appointments where patient_id = %s and status = 'booked' and source = 'ai'",
            (patient,),
        ).fetchone()[0]
        assert booked == 1
        print("OK: summary created and validated; booking continued after a restart. Rolled back.")
    finally:
        conn.rollback()
        conn.close()
        pool.close()
