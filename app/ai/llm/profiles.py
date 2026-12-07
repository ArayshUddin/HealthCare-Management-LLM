from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from app.core.config import ProviderName, Settings


@dataclass(frozen=True)
class ModelProfile:
    name: str
    primary_provider: ProviderName
    models_by_provider: Mapping[str, str]
    timeout_seconds: float
    max_output_tokens: int
    temperature: float


def build_model_profiles(settings: Settings) -> dict[str, ModelProfile]:
    provider_models = {
        "gemini": {
            "fast": settings.gemini_model_fast,
            "balanced": settings.gemini_model_balanced,
            "reasoning": settings.gemini_model_reasoning,
        },
        "groq": {
            "fast": settings.groq_model_fast,
            "balanced": settings.groq_model_balanced,
            "reasoning": settings.groq_model_reasoning,
        },
        "openrouter": {
            "fast": settings.openrouter_model_fast,
            "balanced": settings.openrouter_model_balanced,
            "reasoning": settings.openrouter_model_reasoning,
        },
    }
    primary_providers = {
        "fast": settings.llm_fast_provider,
        "balanced": settings.llm_balanced_provider,
        "reasoning": settings.llm_reasoning_provider,
    }
    output_limits = {
        "fast": settings.llm_fast_max_output_tokens,
        "balanced": settings.llm_balanced_max_output_tokens,
        "reasoning": settings.llm_reasoning_max_output_tokens,
    }
    timeouts = {
        "fast": settings.llm_fast_timeout_seconds,
        "balanced": settings.llm_balanced_timeout_seconds,
        "reasoning": settings.llm_reasoning_timeout_seconds,
    }
    temperatures = {
        "fast": settings.llm_fast_temperature,
        "balanced": settings.llm_balanced_temperature,
        "reasoning": settings.llm_reasoning_temperature,
    }

    return {
        name: ModelProfile(
            name=name,
            primary_provider=primary_providers[name],
            models_by_provider=MappingProxyType(
                {
                    provider: models[name]
                    for provider, models in provider_models.items()
                    if models[name].strip()
                }
            ),
            timeout_seconds=timeouts[name],
            max_output_tokens=output_limits[name],
            temperature=temperatures[name],
        )
        for name in primary_providers
    }
