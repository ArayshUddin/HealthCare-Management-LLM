import asyncio

import pytest
from pydantic import SecretStr

from app.ai.llm.errors import NoAvailableAPIKeyError
from app.ai.llm.key_pool import APIKeyPool, APIKeyPoolStatus, parse_api_keys
from app.core.config import Settings


def test_key_pool_round_robins_without_exposing_credentials() -> None:
    pool = APIKeyPool("gemini", [" key-one ", "key-two", "key-one"])

    async def exercise() -> tuple[str, str, APIKeyPoolStatus]:
        first = await pool.acquire()
        second = await pool.acquire()
        status = await pool.status()
        return first.secret.get_secret_value(), second.secret.get_secret_value(), status

    first, second, status = asyncio.run(exercise())

    assert (first, second) == ("key-one", "key-two")
    assert status.configured_keys == 2
    assert "key-one" not in repr(pool)


def test_rate_limited_key_recovers_after_cooldown() -> None:
    now = [100.0]
    pool = APIKeyPool("groq", ["key-one"], clock=lambda: now[0])

    async def exercise() -> str:
        lease = await pool.acquire()
        await pool.mark_rate_limited(lease.key_id, 10)
        with pytest.raises(NoAvailableAPIKeyError):
            await pool.acquire()
        now[0] += 10
        return (await pool.acquire()).secret.get_secret_value()

    assert asyncio.run(exercise()) == "key-one"


def test_concurrent_success_does_not_clear_rate_limit_cooldown() -> None:
    pool = APIKeyPool("gemini", ["key-one"])

    async def exercise() -> APIKeyPoolStatus:
        rate_limited_lease = await pool.acquire()
        concurrent_lease = await pool.acquire()
        await pool.mark_rate_limited(rate_limited_lease.key_id, 30)
        await pool.mark_success(concurrent_lease.key_id)
        return await pool.status()

    status = asyncio.run(exercise())

    assert status.cooling_down_keys == 1
    assert status.available_keys == 0


def test_invalid_key_is_disabled() -> None:
    pool = APIKeyPool("openrouter", ["invalid-key"])

    async def exercise():
        lease = await pool.acquire()
        await pool.mark_invalid(lease.key_id)
        return await pool.status()

    status = asyncio.run(exercise())

    assert status.disabled_keys == 1
    assert status.available_keys == 0


def test_api_key_parser_supports_comma_and_newline_separated_values() -> None:
    assert parse_api_keys(SecretStr("one, two\nthree")) == ["one", "two", "three"]


def test_settings_load_key_lists_as_masked_environment_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEYS", "first-secret,second-secret")
    settings = Settings(_env_file=None)

    assert parse_api_keys(settings.gemini_api_keys) == [
        "first-secret",
        "second-secret",
    ]
    assert "first-secret" not in repr(settings)
