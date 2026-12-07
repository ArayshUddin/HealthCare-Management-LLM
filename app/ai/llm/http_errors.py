"""Shared HTTP status -> LLMProviderError mapping for provider clients."""

import httpx

from app.ai.llm.errors import LLMProviderError
from app.ai.llm.key_pool import APIKeyPool


def retry_after_seconds(response: httpx.Response, default: float) -> float:
    header = response.headers.get("retry-after")
    if header is not None:
        try:
            return max(float(header), 0.0)
        except ValueError:
            pass
    return default


def transport_error(provider: str, exc: httpx.RequestError) -> LLMProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return LLMProviderError(
            provider,
            "timeout",
            f"Provider '{provider}' timed out.",
            retryable=True,
            fallback_allowed=True,
        )
    return LLMProviderError(
        provider,
        "connection",
        f"Provider '{provider}' could not be reached.",
        retryable=True,
        fallback_allowed=True,
    )


async def raise_for_provider_status(
    provider: str,
    response: httpx.Response,
    *,
    key_pool: APIKeyPool,
    key_id: str,
    rate_limit_cooldown_seconds: float,
) -> None:
    """Raise a classified error for a failed response; update key health.

    Error messages never contain the API key or the response body.
    """
    status = response.status_code
    if not response.is_error:
        return
    if status == 401:
        await key_pool.mark_invalid(key_id)
        raise LLMProviderError(
            provider,
            "invalid_credentials",
            f"Provider '{provider}' rejected a configured credential.",
            retryable=True,
            fallback_allowed=True,
        )
    if status == 429:
        cooldown = retry_after_seconds(response, rate_limit_cooldown_seconds)
        await key_pool.mark_rate_limited(key_id, cooldown)
        raise LLMProviderError(
            provider,
            "rate_limit",
            f"Provider '{provider}' rate limit was reached.",
            retryable=False,
            fallback_allowed=True,
            retry_after_seconds=cooldown,
        )
    if status == 402:
        raise LLMProviderError(
            provider,
            "provider_quota_exhausted",
            f"Provider '{provider}' reported an exhausted account quota.",
            retryable=False,
            fallback_allowed=True,
        )
    if status in {408, 409} or status >= 500:
        raise LLMProviderError(
            provider,
            "provider_unavailable",
            f"Provider '{provider}' returned HTTP {status}.",
            retryable=True,
            fallback_allowed=True,
            retry_after_seconds=retry_after_seconds(response, rate_limit_cooldown_seconds),
        )
    raise LLMProviderError(
        provider,
        "invalid_request",
        f"Provider '{provider}' rejected the request with HTTP {status}.",
        retryable=False,
        fallback_allowed=False,
    )
