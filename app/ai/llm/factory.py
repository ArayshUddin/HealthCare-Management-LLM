import httpx

from app.ai.llm.key_pool import parse_api_keys
from app.ai.llm.manager import LLMProviderManager
from app.ai.llm.profiles import build_model_profiles
from app.ai.llm.providers.base import LLMProvider
from app.ai.llm.providers.gemini import GeminiProvider
from app.ai.llm.providers.groq import GroqProvider
from app.ai.llm.providers.openrouter import OpenRouterProvider
from app.core.config import Settings, get_settings


def create_llm_provider_manager(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LLMProviderManager:
    app_settings = settings or get_settings()
    provider_timeout = max(
        app_settings.llm_fast_timeout_seconds,
        app_settings.llm_balanced_timeout_seconds,
        app_settings.llm_reasoning_timeout_seconds,
    )
    provider_specs = (
        (GeminiProvider, parse_api_keys(app_settings.gemini_api_keys), app_settings.gemini_reasoning_effort),
        (GroqProvider, parse_api_keys(app_settings.groq_api_keys), app_settings.groq_reasoning_effort),
        (
            OpenRouterProvider,
            parse_api_keys(app_settings.openrouter_api_keys),
            app_settings.openrouter_reasoning_effort,
        ),
    )
    providers: dict[str, LLMProvider] = {}
    for provider_class, keys, reasoning_effort in provider_specs:
        if keys:
            provider = provider_class(
                keys,
                timeout_seconds=provider_timeout,
                key_rate_limit_cooldown_seconds=(
                    app_settings.llm_key_rate_limit_cooldown_seconds
                ),
                reasoning_effort=reasoning_effort,
                transport=transport,
            )
            providers[provider.name] = provider

    fallbacks = tuple(dict.fromkeys(
        name.strip().lower()
        for name in app_settings.llm_fallback_providers.split(",")
        if name.strip().lower() in {"gemini", "groq", "openrouter"}
    ))
    return LLMProviderManager(
        providers,
        build_model_profiles(app_settings),
        fallback_providers=fallbacks,
        max_retries_per_provider=app_settings.llm_max_retries_per_provider,
        retry_base_delay_seconds=app_settings.llm_retry_base_delay_seconds,
        retry_max_delay_seconds=app_settings.llm_retry_max_delay_seconds,
        circuit_failure_threshold=app_settings.llm_circuit_failure_threshold,
        circuit_recovery_seconds=app_settings.llm_circuit_recovery_seconds,
    )
