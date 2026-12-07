from __future__ import annotations

from typing import ClassVar

import httpx

from app.ai.llm.errors import LLMProviderError
from app.ai.llm.http_errors import raise_for_provider_status, transport_error
from app.ai.llm.key_pool import APIKeyPool, APIKeyPoolStatus
from app.ai.llm.providers.base import (
    ChatCompletionResponse,
    ProviderChatRequest,
    TokenUsage,
)


class OpenAICompatibleProvider:
    name: ClassVar[str]
    base_url: ClassVar[str]

    def __init__(
        self,
        api_keys: list[str],
        *,
        timeout_seconds: float,
        key_rate_limit_cooldown_seconds: float,
        reasoning_effort: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._reasoning_effort = reasoning_effort
        self._key_pool = APIKeyPool(self.name, api_keys)
        self._key_rate_limit_cooldown_seconds = key_rate_limit_cooldown_seconds
        self._client = httpx.AsyncClient(
            base_url=f"{self.base_url.rstrip('/')}/",
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def key_count(self) -> int:
        return self._key_pool.key_count

    async def key_status(self) -> APIKeyPoolStatus:
        return await self._key_pool.status()

    async def complete(self, request: ProviderChatRequest) -> ChatCompletionResponse:
        body = {
            "model": request.model,
            "messages": [message.model_dump(mode="json") for message in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        lease = await self._key_pool.acquire()
        try:
            response = await self._client.post(
                "chat/completions",
                headers={
                    "Authorization": f"Bearer {lease.secret.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=request.timeout_seconds,
            )
        except httpx.RequestError as exc:
            raise transport_error(self.name, exc) from exc

        await raise_for_provider_status(
            self.name,
            response,
            key_pool=self._key_pool,
            key_id=lease.key_id,
            rate_limit_cooldown_seconds=self._key_rate_limit_cooldown_seconds,
        )

        try:
            payload = response.json()
            choice = payload["choices"][0]["message"]
            content = choice["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Completion content was empty.")
            usage_payload = payload.get("usage")
            usage = None
            if isinstance(usage_payload, dict):
                prompt_tokens = usage_payload.get("prompt_tokens")
                completion_tokens = usage_payload.get("completion_tokens")
                if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
                    usage = TokenUsage(
                        input_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                    )
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise LLMProviderError(
                self.name,
                "malformed_response",
                f"Provider '{self.name}' returned an invalid completion response.",
                retryable=True,
                fallback_allowed=True,
            ) from exc

        await self._key_pool.mark_success(lease.key_id)
        return ChatCompletionResponse(
            content=content,
            provider=self.name,
            model=request.model,
            usage=usage,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
