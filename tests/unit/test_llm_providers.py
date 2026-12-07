import asyncio
import json

import httpx
import pytest

from app.ai.llm.errors import LLMProviderError
from app.ai.llm.providers.base import ChatMessage, ProviderChatRequest
from app.ai.llm.providers.gemini import GeminiProvider
from app.ai.llm.providers.groq import GroqProvider
from app.ai.llm.providers.openrouter import OpenRouterProvider
from app.ai.llm.providers.openai_compatible import OpenAICompatibleProvider


def _request(model: str) -> ProviderChatRequest:
    return ProviderChatRequest(
        messages=[ChatMessage(role="user", content="Hello")],
        model=model,
        temperature=0.2,
        max_output_tokens=64,
        timeout_seconds=2,
    )


@pytest.mark.parametrize(
    ("provider_class", "expected_url"),
    [
        (GeminiProvider, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
        (GroqProvider, "https://api.groq.com/openai/v1/chat/completions"),
        (OpenRouterProvider, "https://openrouter.ai/api/v1/chat/completions"),
    ],
)
def test_provider_uses_configured_openai_compatible_endpoint(
    provider_class: type[OpenAICompatibleProvider],
    expected_url: str,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Provider response"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            },
        )

    provider = provider_class(
        ["secret-one", "secret-two"],
        timeout_seconds=2,
        key_rate_limit_cooldown_seconds=30,
        transport=httpx.MockTransport(handler),
    )

    async def exercise() -> None:
        first = await provider.complete(_request("configured-model"))
        second = await provider.complete(_request("configured-model"))
        assert first.content == second.content == "Provider response"
        assert first.usage is not None
        assert first.usage.input_tokens == 2
        assert first.usage.output_tokens == 3
        await provider.aclose()

    asyncio.run(exercise())

    assert str(requests[0].url) == expected_url
    assert requests[0].headers["Authorization"] == "Bearer secret-one"
    assert requests[1].headers["Authorization"] == "Bearer secret-two"
    body = json.loads(requests[0].content)
    assert body["model"] == "configured-model"
    assert body["max_tokens"] == 64


def test_provider_rate_limits_key_and_does_not_include_key_in_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "45"})

    provider = GroqProvider(
        ["sensitive-key"],
        timeout_seconds=2,
        key_rate_limit_cooldown_seconds=30,
        transport=httpx.MockTransport(handler),
    )

    async def exercise() -> tuple[LLMProviderError, object]:
        try:
            await provider.complete(_request("configured-model"))
        except LLMProviderError as exc:
            return exc, await provider.key_status()
        finally:
            await provider.aclose()
        raise AssertionError("Expected provider rate-limit error.")

    error, status = asyncio.run(exercise())

    assert error.category == "rate_limit"
    assert error.retry_after_seconds == 45
    assert "sensitive-key" not in str(error)
    assert status.cooling_down_keys == 1
