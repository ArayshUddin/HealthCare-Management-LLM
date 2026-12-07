import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.ai.llm.circuit_breaker import CircuitBreaker
from app.ai.llm.errors import LLMProviderError, LLMRequestFailedError
from app.ai.llm.profiles import ModelProfile
from app.ai.llm.providers.base import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    LLMProvider,
    ProviderChatRequest,
)
from app.ai.llm.retry import sleep_before_retry
from app.ai.llm.usage import UsageTracker


@dataclass
class _ProviderMetrics:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    last_error_category: str | None = None


class LLMProviderManager:
    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        profiles: Mapping[str, ModelProfile],
        *,
        fallback_providers: tuple[str, ...],
        max_retries_per_provider: int,
        retry_base_delay_seconds: float,
        retry_max_delay_seconds: float,
        circuit_failure_threshold: int,
        circuit_recovery_seconds: float,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._providers = dict(providers)
        self._profiles = dict(profiles)
        self._fallback_providers = fallback_providers
        self._max_retries_per_provider = max_retries_per_provider
        self._retry_base_delay_seconds = retry_base_delay_seconds
        self._retry_max_delay_seconds = retry_max_delay_seconds
        self._sleeper = sleeper
        self._clock = clock
        self._breakers = {
            name: CircuitBreaker(
                failure_threshold=circuit_failure_threshold,
                recovery_seconds=circuit_recovery_seconds,
                clock=clock,
            )
            for name in providers
        }
        self._metrics = {name: _ProviderMetrics() for name in providers}
        self.usage = UsageTracker()

    async def complete(
        self,
        profile_name: str,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        try:
            response = await self._complete(profile_name, request)
        except LLMRequestFailedError:
            self.usage.failure(profile_name)
            raise
        profile = self._profiles.get(profile_name)
        self.usage.success(
            profile_name,
            fallback=profile is not None and response.provider != profile.primary_provider,
            input_tokens=response.usage.input_tokens if response.usage else 0,
            output_tokens=response.usage.output_tokens if response.usage else 0,
        )
        return response

    def usage_snapshot(self) -> dict:
        return self.usage.snapshot()

    def profile_names(self) -> list[str]:
        return sorted(self._profiles)

    async def _complete(
        self,
        profile_name: str,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        profile = self._profiles.get(profile_name)
        if profile is None:
            raise LLMRequestFailedError(profile_name, ["Unknown model profile."])

        provider_order = (profile.primary_provider,) + tuple(
            provider
            for provider in self._fallback_providers
            if provider != profile.primary_provider
        )
        failures: list[str] = []

        for provider_name in provider_order:
            provider = self._providers.get(provider_name)
            model = profile.models_by_provider.get(provider_name)
            if provider is None or not model:
                failures.append(f"{provider_name}: not configured for this profile")
                continue

            breaker = self._breakers[provider_name]
            if not await breaker.allow_request():
                failures.append(f"{provider_name}: circuit breaker is open")
                continue

            provider_request = ProviderChatRequest(
                messages=request.messages,
                model=model,
                temperature=(
                    request.temperature
                    if request.temperature is not None
                    else profile.temperature
                ),
                max_output_tokens=min(
                    request.max_output_tokens or profile.max_output_tokens,
                    profile.max_output_tokens,
                ),
                timeout_seconds=profile.timeout_seconds,
            )

            should_fallback = False
            for attempt in range(self._max_retries_per_provider + 1):
                metrics = self._metrics[provider_name]
                metrics.requests += 1
                started = self._clock()
                try:
                    response = await asyncio.wait_for(
                        provider.complete(provider_request),
                        timeout=profile.timeout_seconds,
                    )
                except LLMProviderError as exc:
                    await breaker.record_failure(exc.retry_after_seconds)
                    self.usage.provider_error(profile_name, provider_name, exc.category)
                    metrics.failures += 1
                    metrics.last_error_category = exc.category
                    metrics.latency_ms += (self._clock() - started) * 1000
                    if not exc.retryable or attempt >= self._max_retries_per_provider:
                        if not exc.fallback_allowed:
                            raise LLMRequestFailedError(
                                profile_name,
                                [f"{provider_name}: {exc.category}"],
                            ) from exc
                        failures.append(f"{provider_name}: {exc.category}")
                        should_fallback = True
                        break
                    if (
                        exc.retry_after_seconds is not None
                        and exc.retry_after_seconds > self._retry_max_delay_seconds
                    ):
                        failures.append(f"{provider_name}: retry-after exceeds retry budget")
                        should_fallback = True
                        break
                    await sleep_before_retry(
                        attempt,
                        base_seconds=self._retry_base_delay_seconds,
                        max_seconds=self._retry_max_delay_seconds,
                        retry_after_seconds=exc.retry_after_seconds,
                        sleeper=self._sleeper,
                    )
                except TimeoutError:
                    await breaker.record_failure()
                    self.usage.provider_error(profile_name, provider_name, "timeout")
                    metrics.failures += 1
                    metrics.last_error_category = "timeout"
                    metrics.latency_ms += (self._clock() - started) * 1000
                    if attempt >= self._max_retries_per_provider:
                        failures.append(f"{provider_name}: timeout")
                        should_fallback = True
                        break
                    await sleep_before_retry(
                        attempt,
                        base_seconds=self._retry_base_delay_seconds,
                        max_seconds=self._retry_max_delay_seconds,
                        sleeper=self._sleeper,
                    )
                else:
                    await breaker.record_success()
                    metrics.successes += 1
                    metrics.latency_ms += (self._clock() - started) * 1000
                    if response.usage is not None:
                        metrics.input_tokens += response.usage.input_tokens
                        metrics.output_tokens += response.usage.output_tokens
                    return response

            if not should_fallback:
                failures.append(f"{provider_name}: exhausted retry attempts")

        raise LLMRequestFailedError(profile_name, failures)

    async def health_status(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for name, provider in self._providers.items():
            key_status = await provider.key_status()
            metrics = self._metrics[name]
            result[name] = {
                "configured_keys": key_status.configured_keys,
                "available_keys": key_status.available_keys,
                "cooling_down_keys": key_status.cooling_down_keys,
                "disabled_keys": key_status.disabled_keys,
                "keys": [
                    {
                        "id": key.key_id,
                        "failure_count": key.failure_count,
                        "available": key.available,
                        "cooling_down": key.cooling_down,
                        "disabled": key.disabled,
                    }
                    for key in key_status.keys
                ],
                "circuit_state": await self._breakers[name].state(),
                "requests": metrics.requests,
                "successes": metrics.successes,
                "failures": metrics.failures,
                "input_tokens": metrics.input_tokens,
                "output_tokens": metrics.output_tokens,
                "average_latency_ms": (
                    metrics.latency_ms / metrics.requests if metrics.requests else 0.0
                ),
                "last_error_category": metrics.last_error_category,
            }
        return result

    async def aclose(self) -> None:
        await asyncio.gather(
            *(provider.aclose() for provider in self._providers.values())
        )
