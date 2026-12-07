"""Postgres (Supabase) implementation of DocumentRepository + KnowledgeStore.

Uses synchronous psycopg in worker threads: async psycopg does not run on the
Windows default (Proactor) event loop, and these calls are few per request.

The AI service only updates ``documents.status`` / ``documents.error``; rows
are created by the web app.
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

from app.ai.rag.schemas import DocumentRecord, DocumentStatus, SearchCandidate, StoredChunk

ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]

_CANDIDATE_COLUMNS = """
    c.id as chunk_id, c.document_id, d.name as document_name, c.heading, c.content,
    c.page_start, c.page_end
"""
_SEARCHABLE = """
    d.status = 'indexed'
    and coalesce((c.metadata->>'injection_suspected')::boolean, false) = false
"""


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.8g}" for value in vector) + "]"


class PostgresKnowledgeBase:
    def __init__(self, connection: ConnectionFactory) -> None:
        self._connection = connection

    async def _run(self, fn: Callable[[psycopg.Connection], Any]) -> Any:
        def work() -> Any:
            with self._connection() as conn:
                return fn(conn)

        return await asyncio.to_thread(work)

    # --- DocumentRepository ------------------------------------------------
    async def get(self, document_id: UUID) -> DocumentRecord | None:
        def query(conn: psycopg.Connection) -> DocumentRecord | None:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "select id, name, sha256, storage_path, status from public.documents where id = %s",
                    (document_id,),
                )
                row = cur.fetchone()
            return DocumentRecord(**row) if row else None

        return await self._run(query)

    async def set_status(
        self, document_id: UUID, status: DocumentStatus, error: str | None = None
    ) -> None:
        def update(conn: psycopg.Connection) -> None:
            conn.execute(
                "update public.documents set status = %s, error = %s, updated_at = now() where id = %s",
                (status, error, document_id),
            )

        await self._run(update)

    async def list_by_status(self, status: DocumentStatus) -> list[DocumentRecord]:
        def query(conn: psycopg.Connection) -> list[DocumentRecord]:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "select id, name, sha256, storage_path, status from public.documents "
                    "where status = %s order by created_at",
                    (status,),
                )
                return [DocumentRecord(**row) for row in cur.fetchall()]

        return await self._run(query)

    # --- KnowledgeStore ----------------------------------------------------
    async def replace_chunks(self, document_id: UUID, chunks: list[StoredChunk]) -> None:
        def write(conn: psycopg.Connection) -> None:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("delete from public.knowledge_chunks where document_id = %s", (document_id,))
                cur.executemany(
                    """
                    insert into public.knowledge_chunks (
                        document_id, chunk_index, heading, content, page_start, page_end,
                        token_count, content_sha256, embedding, embedding_model, metadata
                    ) values (%s, %s, %s, %s, %s, %s, %s, %s, %s::extensions.vector, %s, %s)
                    """,
                    [
                        (
                            document_id,
                            chunk.chunk_index,
                            chunk.heading,
                            chunk.content,
                            chunk.page_start,
                            chunk.page_end,
                            chunk.token_count,
                            chunk.content_sha256,
                            _vector_literal(chunk.embedding),
                            chunk.embedding_model,
                            Jsonb(chunk.metadata),
                        )
                        for chunk in chunks
                    ],
                )

        await self._run(write)

    async def count_chunks(self, document_id: UUID) -> int:
        def query(conn: psycopg.Connection) -> int:
            row = conn.execute(
                "select count(*) from public.knowledge_chunks where document_id = %s",
                (document_id,),
            ).fetchone()
            return int(row[0])

        return await self._run(query)

    async def semantic_search(
        self, vector: list[float], *, embedding_model: str, limit: int
    ) -> list[SearchCandidate]:
        sql = f"""
            select {_CANDIDATE_COLUMNS},
                   1 - (c.embedding operator(extensions.<=>) %(v)s::extensions.vector) as score
            from public.knowledge_chunks c
            join public.documents d on d.id = c.document_id
            where {_SEARCHABLE} and c.embedding_model = %(model)s
            order by c.embedding operator(extensions.<=>) %(v)s::extensions.vector
            limit %(limit)s
        """
        params = {"v": _vector_literal(vector), "model": embedding_model, "limit": limit}
        return await self._run(lambda conn: self._candidates(conn, sql, params))

    async def keyword_search(self, terms: list[str], *, limit: int) -> list[SearchCandidate]:
        if not terms:
            return []
        # Terms come from keyword_terms(): \w+ tokens only, so no tsquery syntax.
        tsquery = " | ".join(f"{term}:*" for term in terms)
        sql = f"""
            select {_CANDIDATE_COLUMNS}, ts_rank_cd(c.fts, q) as score
            from public.knowledge_chunks c
            join public.documents d on d.id = c.document_id,
                 to_tsquery('simple', %(q)s) q
            where {_SEARCHABLE} and c.fts @@ q
            order by score desc
            limit %(limit)s
        """
        return await self._run(lambda conn: self._candidates(conn, sql, {"q": tsquery, "limit": limit}))

    @staticmethod
    def _candidates(conn: psycopg.Connection, sql: str, params: dict) -> list[SearchCandidate]:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return [SearchCandidate(**row) for row in cur.fetchall()]
