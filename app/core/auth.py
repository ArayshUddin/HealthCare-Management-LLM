"""Authentication (Supabase Auth access tokens) and staff lookup.

Identity comes only from a verified access token: user ids, roles or clinic
ids in request bodies are never trusted. Tokens are verified by Supabase Auth
itself (``GET /auth/v1/user``), which also rejects revoked sessions; results
are cached for a few seconds to avoid a round-trip on every request.
Roles come from the web app's ``staff`` table (``staff.id`` = auth user id).
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Literal, Protocol
from uuid import UUID

import httpx
import psycopg
from pydantic import BaseModel

StaffRole = Literal["admin", "receptionist", "schedule_manager", "doctor"]


class AuthError(Exception):
    """Token missing, invalid or expired (HTTP 401)."""


class AuthUnavailableError(Exception):
    """Auth provider could not be reached (HTTP 503)."""


class StaffMember(BaseModel):
    user_id: UUID
    role: StaffRole
    active: bool
    name: str = "Staff member"


class StaffDirectory(Protocol):
    async def get(self, user_id: UUID) -> StaffMember | None: ...


class PatientDirectory(Protocol):
    async def patient_id_for(self, user_id: UUID) -> UUID | None:
        """The ``patients.id`` linked to this auth user, if any."""
        ...


class AuthenticatedUser(BaseModel):
    user_id: UUID
    kind: Literal["patient", "staff"]
    staff_role: StaffRole | None = None
    patient_id: UUID | None = None


class PostgresPatientDirectory:
    def __init__(self, connection: Callable[[], AbstractContextManager[psycopg.Connection]]) -> None:
        self._connection = connection

    async def patient_id_for(self, user_id: UUID) -> UUID | None:
        def query() -> UUID | None:
            with self._connection() as conn:
                row = conn.execute("select id from public.patients where user_id = %s", (user_id,)).fetchone()
            return row[0] if row else None

        return await asyncio.to_thread(query)


class PostgresStaffDirectory:
    def __init__(self, connection: Callable[[], AbstractContextManager[psycopg.Connection]]) -> None:
        self._connection = connection

    async def get(self, user_id: UUID) -> StaffMember | None:
        def query() -> StaffMember | None:
            with self._connection() as conn:
                row = conn.execute(
                    "select id, role, active, full_name from public.staff where id = %s", (user_id,)
                ).fetchone()
            return StaffMember(user_id=row[0], role=row[1], active=row[2], name=row[3]) if row else None

        return await asyncio.to_thread(query)


class SupabaseTokenVerifier:
    def __init__(
        self,
        supabase_url: str,
        api_key: str,
        *,
        cache_seconds: float = 30.0,
        max_cache_entries: int = 1024,
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=f"{supabase_url.rstrip('/')}/auth/v1/",
            headers={"apikey": api_key},
            timeout=timeout_seconds,
            transport=transport,
        )
        self._cache_seconds = cache_seconds
        self._max_entries = max_cache_entries
        self._clock = clock
        self._cache: dict[str, tuple[float, UUID]] = {}

    async def verify(self, token: str) -> UUID:
        if not token or len(token) > 8192:
            raise AuthError("Invalid access token.")
        # Cache by hash: raw tokens are never stored or logged.
        key = hashlib.sha256(token.encode()).hexdigest()
        now = self._clock()
        cached = self._cache.get(key)
        if cached and cached[0] > now:
            return cached[1]

        try:
            response = await self._client.get("user", headers={"Authorization": f"Bearer {token}"})
        except httpx.RequestError as exc:
            raise AuthUnavailableError("Authentication service could not be reached.") from exc
        if response.status_code in {401, 403}:
            raise AuthError("Invalid or expired access token.")
        if response.is_error:
            raise AuthUnavailableError(f"Authentication service returned HTTP {response.status_code}.")
        try:
            user_id = UUID(response.json()["id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AuthUnavailableError("Authentication service returned an invalid response.") from exc

        if self._cache_seconds > 0:
            if len(self._cache) >= self._max_entries:
                self._cache = {k: v for k, v in self._cache.items() if v[0] > now}
                if len(self._cache) >= self._max_entries:
                    self._cache.clear()
            self._cache[key] = (now + self._cache_seconds, user_id)
        return user_id

    async def aclose(self) -> None:
        await self._client.aclose()


class AuthService:
    def __init__(
        self,
        verifier: SupabaseTokenVerifier,
        staff: StaffDirectory,
        patients: PatientDirectory | None = None,
    ) -> None:
        self.verifier = verifier
        self.staff = staff
        self.patients = patients

    async def aclose(self) -> None:
        await self.verifier.aclose()
