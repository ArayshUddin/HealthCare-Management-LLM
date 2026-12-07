"""LIVE handoff test against the real database, ROLLED BACK.

A temporary test patient chats through the real ChatService (real router,
real FAST model for the reason line, Postgres stores). Everything runs in one
transaction that is rolled back, so staff never see the test notifications.
Skipped unless RUN_LIVE_TESTS=1.

    $env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_handoff_live.py -s
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import nullcontext
from pathlib import Path

import psycopg
import pytest

from app.ai.agents.graph import ChatGraph
from app.ai.agents.handoff import HandoffAgent
from app.ai.agents.receptionist.agent import ReceptionistAgent
from app.ai.agents.router import MessageRouter
from app.ai.conversations.pg_store import PostgresConversationStore
from app.ai.handoff.pg_repository import PostgresHandoffRepository
from app.ai.handoff.service import HandoffService
from app.ai.llm.factory import create_llm_provider_manager
from app.ai.rag.factory import create_db_pool, create_rag_components
from app.ai.services.chat_service import ChatService
from app.core.config import Settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="live test: set RUN_LIVE_TESTS=1"
)
MIGRATION_002 = Path(__file__).resolve().parents[2] / "migrations" / "002_ai_conversation_state.sql"


def test_live_handoff_rolled_back() -> None:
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
            "insert into public.patients (full_name, phone) values ('[live-test] handoff', %s) returning id",
            (f"+920000{uuid.uuid4().int % 10**6:06d}",),
        ).fetchone()[0]
        staff_to_notify = conn.execute(
            "select count(*) from public.staff where active and role in ('admin', 'receptionist')"
        ).fetchone()[0]

        in_txn = lambda: nullcontext(conn)  # noqa: E731
        handoffs = HandoffService(PostgresHandoffRepository(in_txn), llm)
        graph = ChatGraph(MessageRouter(llm), ReceptionistAgent(llm, rag.search), None, HandoffAgent(handoffs))
        chat = ChatService(PostgresConversationStore(in_txn), graph, handoffs)

        async def run():
            first = await chat.handle(patient, "I was charged twice for my last visit, I want to speak to someone", None)
            again = await chat.handle(patient, "Kisi insaan se baat karwa dein please", first.conversation_id)
            later = await chat.handle(patient, "What are your opening hours?", first.conversation_id)
            await rag.aclose()
            await llm.aclose()
            return first, again, later

        first, again, later = asyncio.run(run())
        for label, turn in (("first", first), ("again", again), ("later", later)):
            print(f"\n[{label}] agent={turn.agent} outcome={turn.outcome} handoff_required={turn.handoff_required}"
                  f"\n   {turn.text}")

        assert (first.agent, first.outcome, first.handoff_required) == ("handoff", "handoff_created", True)
        # Once a handoff is open the AI steps back for every message, including
        # a second "talk to a person" (no duplicate handoff is created).
        assert again.outcome == "awaiting_staff" and again.language == "roman_ur"
        assert later.outcome == "awaiting_staff"

        rows = conn.execute(
            "select reason, priority, status from public.handoffs where conversation_id = %s",
            (first.conversation_id,),
        ).fetchall()
        assert len(rows) == 1, "exactly one handoff"
        reason, priority, status = rows[0]
        print(f"\nhandoff row: priority={priority} status={status} reason={reason!r}")
        assert priority == "high" and status == "pending"  # billing dispute -> high

        conv_status = conn.execute(
            "select status from public.conversations where id = %s", (first.conversation_id,)
        ).fetchone()[0]
        assert conv_status == "needs_human"
        senders = [s for (s,) in conn.execute(
            "select sender_type from public.messages where conversation_id = %s order by created_at",
            (first.conversation_id,),
        ).fetchall()]
        assert senders == ["patient", "system", "ai", "patient", "ai", "patient", "ai"]
        # Notified exactly once per desk staff member, by the web app's trigger.
        notified = conn.execute(
            "select count(*) from public.staff_notifications where kind = 'handoff' and body = %s",
            (reason,),
        ).fetchone()[0]
        assert notified == staff_to_notify, (notified, staff_to_notify)
        audit = conn.execute(
            "select count(*) from public.audit_logs where action = 'handoff.create' and actor_id = 'ai-assistant'"
        ).fetchone()[0]
        assert audit == 1
        print(f"OK: 1 handoff, conversation needs_human, system message, {notified} staff notified, audit row. Rolled back.")
    finally:
        conn.rollback()
        conn.close()
        pool.close()
