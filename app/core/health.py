"""Component checks for the health and admin status endpoints. Never returns
secrets: provider keys appear only as hashed ids and counts."""

from __future__ import annotations

import asyncio
from typing import Any

from psycopg_pool import ConnectionPool

REQUIRED_TABLES = ("knowledge_chunks", "ai_conversation_state")


async def database_check(pool: ConnectionPool | None, *, timeout: float = 3.0) -> dict[str, Any]:
    if pool is None:
        return {"ok": False, "reason": "not configured"}

    def check() -> dict[str, Any]:
        with pool.connection(timeout=timeout) as conn:
            conn.execute("select 1")
            tables = {
                name: conn.execute("select to_regclass(%s) is not null", (f"public.{name}",)).fetchone()[0]
                for name in REQUIRED_TABLES
            }
        return {"ok": True, "tables": tables}

    try:
        return await asyncio.wait_for(asyncio.to_thread(check), timeout=timeout + 1)
    except Exception as exc:  # report the category only
        return {"ok": False, "reason": type(exc).__name__}


def llm_ok(provider_health: dict[str, dict[str, Any]]) -> bool:
    """At least one provider with an available key and a closed/half-open circuit."""
    return any(
        p["available_keys"] > 0 and p["circuit_state"] != "open" for p in provider_health.values()
    )
