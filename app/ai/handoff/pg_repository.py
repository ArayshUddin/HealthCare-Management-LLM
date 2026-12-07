"""Postgres handoff repository over the web app's tables.

One transaction per handoff:
  lock the conversation row (no duplicate open handoffs under concurrency)
  -> insert handoffs (status 'pending'); the web app's trigger
     private.rt_handoffs then notifies admins + receptionists
     ("<patient> needs a person", body = reason) and pushes a realtime event
  -> conversations.status = 'needs_human'
  -> messages: system "Conversation handed to clinic staff."
  -> audit_logs 'handoff.create' (actor 'ai-assistant')
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from app.ai.handoff.models import Handoff, Priority
from app.ai.handoff.repository import SYSTEM_MESSAGE

ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]
_COLUMNS = "id, conversation_id, patient_id, reason, priority, status, created_at"


class PostgresHandoffRepository:
    def __init__(self, connection: ConnectionFactory) -> None:
        self._connection = connection

    async def _run(self, fn: Callable[[psycopg.Connection], Any]) -> Any:
        def work() -> Any:
            with self._connection() as conn:
                return fn(conn)

        return await asyncio.to_thread(work)

    @staticmethod
    def _open(conn: psycopg.Connection, conversation_id: UUID) -> Handoff | None:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"select {_COLUMNS} from public.handoffs where conversation_id = %s "
                "and status <> 'resolved' order by created_at desc limit 1",
                (conversation_id,),
            )
            row = cur.fetchone()
        return Handoff(**row) if row else None

    async def open_for_conversation(self, conversation_id: UUID) -> Handoff | None:
        return await self._run(lambda conn: self._open(conn, conversation_id))

    async def create(
        self, *, conversation_id: UUID, patient_id: UUID, reason: str, priority: Priority
    ) -> tuple[Handoff, bool]:
        def write(conn: psycopg.Connection) -> tuple[Handoff, bool]:
            with conn.transaction():
                conn.execute("select id from public.conversations where id = %s for update", (conversation_id,))
                existing = self._open(conn, conversation_id)
                if existing is not None:
                    return existing, False
                with conn.cursor(row_factory=dict_row) as cur:
                    cur.execute(
                        f"insert into public.handoffs (conversation_id, patient_id, reason, priority, status) "
                        f"values (%s, %s, %s, %s, 'pending') returning {_COLUMNS}",
                        (conversation_id, patient_id, reason, priority),
                    )
                    handoff = Handoff(**cur.fetchone())
                conn.execute(
                    "update public.conversations set status = 'needs_human', updated_at = now() where id = %s",
                    (conversation_id,),
                )
                conn.execute(
                    "insert into public.messages (conversation_id, sender_type, content, created_at) "
                    "values (%s, 'system', %s, clock_timestamp())",
                    (conversation_id, SYSTEM_MESSAGE),
                )
                # Staff are notified by the web app's trigger (private.rt_handoffs)
                # on this insert; notifying here too would double every alert.
                conn.execute(
                    "insert into public.audit_logs (actor_id, actor_name, action, entity, summary) "
                    "values ('ai-assistant', 'AI assistant', 'handoff.create', %s, %s)",
                    (str(handoff.id), f"Handoff created ({priority}): {reason}"),
                )
                return handoff, True

        return await self._run(write)
