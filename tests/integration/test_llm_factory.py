import asyncio
import json

import httpx
from pydantic import SecretStr

from app.ai.llm.factory import create_llm_provider_manager
from app.ai.llm.providers.base import ChatCompletionRequest, ChatMessage
from app.core.config import Settings


def test_factory_wires_configured_provider_without_exposing_credentials() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Configured response"}}]},
        )

    settings = Settings(
        gemini_api_keys=SecretStr("local-secret-one,local-secret-two"),
        llm_fast_provider="gemini",
        llm_fallback_providers="groq,openrouter",
        gemini_model_fast="configured-fast-model",
    )
    manager = create_llm_provider_manager(
        settings,
        transport=httpx.MockTransport(handler),
    )

    async def exercise() -> tuple[str, dict[str, dict[str, object]]]:
        try:
            response = await manager.complete(
                "fast",
                ChatCompletionRequest(
                    messages=[ChatMessage(role="user", content="Hello")],
                ),
            )
            health = await manager.health_status()
            return response.content, health
        finally:
            await manager.aclose()

    content, health = asyncio.run(exercise())

    assert content == "Configured response"
    assert requests[0].headers["Authorization"] == "Bearer local-secret-one"
    assert health["gemini"]["configured_keys"] == 2
    assert health["gemini"]["successes"] == 1
    assert "local-secret-one" not in repr(health)
    assert json.loads(requests[0].content)["model"] == "configured-fast-model"
