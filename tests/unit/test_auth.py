import asyncio
import uuid

import httpx
import pytest

from app.core.auth import AuthError, AuthUnavailableError, SupabaseTokenVerifier

USER_ID = uuid.uuid4()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _verifier(handler, clock=None) -> SupabaseTokenVerifier:
    return SupabaseTokenVerifier(
        "https://proj.supabase.co", "sb_publishable_x", cache_seconds=30,
        transport=httpx.MockTransport(handler), clock=clock or FakeClock(),
    )


def test_valid_token_returns_user_id_and_calls_supabase_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": str(USER_ID), "email": "x@example.com"})

    assert asyncio.run(_verifier(handler).verify("good-token")) == USER_ID
    assert str(seen[0].url) == "https://proj.supabase.co/auth/v1/user"
    assert seen[0].headers["authorization"] == "Bearer good-token"
    assert seen[0].headers["apikey"] == "sb_publishable_x"


def test_verified_tokens_are_cached_briefly_by_hash() -> None:
    calls = 0
    clock = FakeClock()

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"id": str(USER_ID)})

    verifier = _verifier(handler, clock)

    async def run():
        await verifier.verify("tok")
        await verifier.verify("tok")
        clock.now += 31
        await verifier.verify("tok")

    asyncio.run(run())
    assert calls == 2
    assert "tok" not in verifier._cache  # raw token never used as key


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_token_raises_auth_error(status: int) -> None:
    with pytest.raises(AuthError):
        asyncio.run(_verifier(lambda _: httpx.Response(status)).verify("bad"))


def test_auth_outage_is_reported_as_unavailable_not_unauthorized() -> None:
    def down(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    with pytest.raises(AuthUnavailableError):
        asyncio.run(_verifier(down).verify("tok"))
    with pytest.raises(AuthUnavailableError):
        asyncio.run(_verifier(lambda _: httpx.Response(500)).verify("tok"))


def test_empty_or_oversized_token_rejected_without_network() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("must not call Supabase")

    for token in ("", "x" * 9000):
        with pytest.raises(AuthError):
            asyncio.run(_verifier(handler).verify(token))
