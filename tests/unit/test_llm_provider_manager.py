import asyncio
from collections.abc import Awaitable, Callable
from types import MappingProxyType

import pytest

from app.ai.llm.errors import LLMProviderError, LLMRequestFailedError
from app.ai.llm.key_pool import APIKeyPoolStatus
from app.ai.llm.manager import LLMProviderManager
from app.ai.llm.profiles import ModelProfile
from app.ai.llm.providers.base import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ProviderChatRequest,
)


class FakeProvider:
    def __init__(
        self,
        name: str,
        results: list[ChatCompletionResponse | LLMProviderError],
    ) -> None:
        self.name = name
        self.key_count = 1
        self.results = results
        self.requests: list[ProviderChatRequest] = []

    async def complete(self, request: ProviderChatRequest) -> ChatCompletionResponse:
        self.requests.append(request)
        result = self.results.pop(0)
        if isinstance(result, LLMProviderError):
            raise result
        return result

    async def key_status(self) -> APIKeyPoolStatus:
        return APIKeyPoolStatus(1, 1, 0, 0, ())

    async def aclose(self) -> None:
        return None


def _profile() -> ModelProfile:
    return ModelProfile(
        name="fast",
        primary_provider="gemini",
        models_by_provider=MappingProxyType(
            {"gemini": "configured-gemini-model", "groq": "configured-groq-model"}
        ),
        timeout_seconds=1,
        max_output_tokens=128,
        temperature=0.3,
    )


def _manager(
    providers: dict[str, FakeProvider],
    *,
    retries: int = 0,
    sleeper: Callable[[float], Awaitable[None]] | None = None,
) -> LLMProviderManager:
    kwargs = {}
    if sleeper is not None:
        kwargs["sleeper"] = sleeper
    return LLMProviderManager(
        providers,
        {"fast": _profile()},
        fallback_providers=("groq",),
        max_retries_per_provider=retries,
        retry_base_delay_seconds=0,
        retry_max_delay_seconds=1,
        circuit_failure_threshold=3,
        circuit_recovery_seconds=1,
        **kwargs,
    )


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=[{"role": "user", "content": "Hello"}],
    )


def test_manager_dispatches_with_profile_model_and_limits() -> None:
    provider = FakeProvider(
        "gemini",
        [ChatCompletionResponse(content="Mock response", provider="gemini", model="m")],
    )
    manager = _manager({"gemini": provider})

    result = asyncio.run(manager.complete("fast", _request()))

    assert result.content == "Mock response"
    assert provider.requests[0].model == "configured-gemini-model"
    assert provider.requests[0].temperature == 0.3
    assert provider.requests[0].max_output_tokens == 128


def test_manager_falls_back_after_rate_limit() -> None:
    primary = FakeProvider(
        "gemini",
        [
            LLMProviderError(
                "gemini",
                "rate_limit",
                "limited",
                retryable=False,
                fallback_allowed=True,
                retry_after_seconds=1,
            )
        ],
    )
    fallback = FakeProvider(
        "groq",
        [ChatCompletionResponse(content="Fallback response", provider="groq", model="m")],
    )
    manager = _manager({"gemini": primary, "groq": fallback})

    async def complete_and_check_health() -> tuple[
        ChatCompletionResponse, dict[str, dict[str, object]]
    ]:
        result = await manager.complete("fast", _request())
        return result, await manager.health_status()

    result, health = asyncio.run(complete_and_check_health())

    assert result.provider == "groq"
    assert fallback.requests[0].model == "configured-groq-model"
    assert len(primary.requests) == 1
    assert health["gemini"]["circuit_state"] == "open"


def test_manager_retries_transient_error_within_bound() -> None:
    primary = FakeProvider(
        "gemini",
        [
            LLMProviderError(
                "gemini",
                "connection",
                "unavailable",
                retryable=True,
                fallback_allowed=True,
            ),
            ChatCompletionResponse(content="Recovered", provider="gemini", model="m"),
        ],
    )

    async def no_wait(_: float) -> None:
        return None

    manager = _manager({"gemini": primary}, retries=1, sleeper=no_wait)

    result = asyncio.run(manager.complete("fast", _request()))

    assert result.content == "Recovered"
    assert len(primary.requests) == 2


def test_manager_does_not_fallback_for_invalid_request() -> None:
    primary = FakeProvider(
        "gemini",
        [
            LLMProviderError(
                "gemini",
                "invalid_request",
                "bad request",
                retryable=False,
                fallback_allowed=False,
            )
        ],
    )
    fallback = FakeProvider(
        "groq",
        [ChatCompletionResponse(content="Should not run", provider="groq", model="m")],
    )
    manager = _manager({"gemini": primary, "groq": fallback})

    with pytest.raises(LLMRequestFailedError, match="invalid_request"):
        asyncio.run(manager.complete("fast", _request()))
    assert fallback.requests == []


def test_manager_rejects_unknown_profile() -> None:
    manager = _manager({})

    with pytest.raises(LLMRequestFailedError, match="Unknown model profile"):
        asyncio.run(manager.complete("unknown", _request()))
