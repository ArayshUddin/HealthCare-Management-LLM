"""Postgres conversation store over the web app's ``conversations`` and
``messages`` tables (agreed: the AI service writes AI chat history), plus the
AI-owned ``ai_conversation_state`` table (migrations/002).

Message content is stored as sent; it is never logged.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.ai.conversations.store import AgentState, ConversationRecord, SenderType, StoredMessage

ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]
TITLE_MAX = 60
_CONVERSATION_COLUMNS = "id, patient_id as owner_id, status, created_at, updated_at"


class PostgresConversationStore:
    def __init__(self, connection: ConnectionFactory) -> None:
        self._connection = connection

    async def _run(self, fn: Callable[[psycopg.Connection], Any]) -> Any:
        def work() -> Any:
            with self._connection() as conn:
                return fn(conn)

        return await asyncio.to_thread(work)

    async def create(self, owner_id: UUID, title: str) -> ConversationRecord:
        clean = " ".join(title.split())[:TITLE_MAX] or "Chat"

        def write(conn: psycopg.Connection) -> ConversationRecord:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"insert into public.conversations (patient_id, title, status) values (%s, %s, 'open') "
                    f"returning {_CONVERSATION_COLUMNS}",
                    (owner_id, clean),
                )
                return ConversationRecord(**cur.fetchone())

        return await self._run(write)

    async def get(self, conversation_id: UUID) -> ConversationRecord | None:
        def read(conn: psycopg.Connection) -> ConversationRecord | None:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(f"select {_CONVERSATION_COLUMNS} from public.conversations where id = %s", (conversation_id,))
                row = cur.fetchone()
            return ConversationRecord(**row) if row else None

        return await self._run(read)

    async def append(self, conversation_id: UUID, sender_type: SenderType, content: str) -> StoredMessage:
        def write(conn: psycopg.Connection) -> StoredMessage:
            with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
                # clock_timestamp(): unlike now(), it advances within a transaction,
                # so messages written together still sort in the order sent.
                cur.execute(
                    "insert into public.messages (conversation_id, sender_type, content, created_at) "
                    "values (%s, %s, %s, clock_timestamp()) "
                    "returning id, conversation_id, sender_type, content, created_at",
                    (conversation_id, sender_type, content),
                )
                message = StoredMessage(**cur.fetchone())
                cur.execute("update public.conversations set updated_at = now() where id = %s", (conversation_id,))
                return message

        return await self._run(write)

    def _messages(self, conn: psycopg.Connection, conversation_id: UUID, limit: int | None) -> list[StoredMessage]:
        with conn.cursor(row_factory=dict_row) as cur:
            if limit is None:
                cur.execute(
                    "select id, conversation_id, sender_type, content, created_at from public.messages "
                    "where conversation_id = %s order by created_at, id",
                    (conversation_id,),
                )
                return [StoredMessage(**r) for r in cur.fetchall()]
            cur.execute(
                "select id, conversation_id, sender_type, content, created_at from public.messages "
                "where conversation_id = %s order by created_at desc, id desc limit %s",
                (conversation_id, limit),
            )
            return [StoredMessage(**r) for r in reversed(cur.fetchall())]

    async def recent_messages(self, conversation_id: UUID, limit: int) -> list[StoredMessage]:
        if limit <= 0:
            return []
        return await self._run(lambda conn: self._messages(conn, conversation_id, limit))

    async def all_messages(self, conversation_id: UUID) -> list[StoredMessage]:
        return await self._run(lambda conn: self._messages(conn, conversation_id, None))

    async def list_for_owner(self, owner_id: UUID, limit: int) -> list[ConversationRecord]:
        def read(conn: psycopg.Connection) -> list[ConversationRecord]:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"select {_CONVERSATION_COLUMNS} from public.conversations where patient_id = %s "
                    "order by updated_at desc limit %s",
                    (owner_id, limit),
                )
                return [ConversationRecord(**r) for r in cur.fetchall()]

        return await self._run(read)

    async def get_state(self, conversation_id: UUID) -> AgentState:
        def read(conn: psycopg.Connection) -> AgentState:
            row = conn.execute(
                "select active_agent, state from public.ai_conversation_state where conversation_id = %s",
                (conversation_id,),
            ).fetchone()
            return AgentState(active_agent=row[0], state=row[1] or {}) if row else AgentState()

        return await self._run(read)

    async def save_state(self, conversation_id: UUID, state: AgentState) -> None:
        def write(conn: psycopg.Connection) -> None:
            conn.execute(
                """
                insert into public.ai_conversation_state (conversation_id, active_agent, state, updated_at)
                values (%s, %s, %s, now())
                on conflict (conversation_id) do update
                   set active_agent = excluded.active_agent, state = excluded.state, updated_at = now()
                """,
                (conversation_id, state.active_agent, Jsonb(state.state)),
            )

        await self._run(write)
