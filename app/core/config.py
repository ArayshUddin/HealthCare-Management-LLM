from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["gemini", "groq", "openrouter"]
ReasoningEffort = Literal["", "none", "low", "medium", "high"]


class Settings(BaseSettings):
    app_name: str = "Clinic AI Service"
    app_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"

    # Production settings (AI10)
    environment: Literal["development", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False
    # Interactive API docs (/docs, /redoc, /openapi.json); disable in production.
    api_docs_enabled: bool = True
    # Comma-separated browser origins allowed to call this API (the web app).
    cors_origins: str = ""

    gemini_api_keys: SecretStr = SecretStr("")
    groq_api_keys: SecretStr = SecretStr("")
    openrouter_api_keys: SecretStr = SecretStr("")

    llm_fallback_providers: str = "groq,openrouter"
    llm_max_retries_per_provider: int = Field(default=1, ge=0, le=5)
    llm_retry_base_delay_seconds: float = Field(default=0.25, ge=0)
    llm_retry_max_delay_seconds: float = Field(default=2.0, ge=0)
    llm_key_rate_limit_cooldown_seconds: float = Field(default=60.0, gt=0)
    llm_circuit_failure_threshold: int = Field(default=3, ge=1)
    llm_circuit_recovery_seconds: float = Field(default=30.0, gt=0)

    llm_fast_provider: ProviderName = "groq"
    llm_balanced_provider: ProviderName = "gemini"
    llm_reasoning_provider: ProviderName = "openrouter"
    llm_fast_timeout_seconds: float = Field(default=15.0, gt=0)
    llm_balanced_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_reasoning_timeout_seconds: float = Field(default=45.0, gt=0)
    llm_fast_max_output_tokens: int = Field(default=256, gt=0)
    llm_balanced_max_output_tokens: int = Field(default=512, gt=0)
    llm_reasoning_max_output_tokens: int = Field(default=1024, gt=0)
    llm_fast_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_balanced_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_reasoning_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    gemini_model_fast: str = ""
    gemini_model_balanced: str = ""
    gemini_model_reasoning: str = ""
    groq_model_fast: str = ""
    groq_model_balanced: str = ""
    groq_model_reasoning: str = ""
    openrouter_model_fast: str = ""
    openrouter_model_balanced: str = ""
    openrouter_model_reasoning: str = ""

    # Sent as "reasoning_effort" only when set. Reasoning models (e.g. gpt-oss)
    # otherwise spend small output budgets on hidden reasoning and return "".
    gemini_reasoning_effort: ReasoningEffort = ""
    groq_reasoning_effort: ReasoningEffort = ""
    openrouter_reasoning_effort: ReasoningEffort = ""

    # Supabase (server-side only; never sent to clients)
    supabase_url: str = ""
    supabase_publishable_key: SecretStr = SecretStr("")
    supabase_db_url: SecretStr = SecretStr("")
    supabase_secret_key: SecretStr = SecretStr("")
    supabase_knowledge_bucket: str = "knowledge"

    # Embeddings (Gemini native API; independent of chat profiles)
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, gt=0)
    embedding_batch_size: int = Field(default=50, ge=1, le=100)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    embedding_max_attempts: int = Field(default=4, ge=1, le=10)
    embedding_query_cache_size: int = Field(default=256, ge=0)
    embedding_query_task: Literal["RETRIEVAL_QUERY", "QUESTION_ANSWERING"] = "RETRIEVAL_QUERY"

    # RAG chunking and retrieval
    rag_chunk_max_chars: int = Field(default=1200, ge=200)
    rag_chunk_min_chars: int = Field(default=250, ge=0)
    rag_candidate_pool: int = Field(default=20, ge=1, le=100)
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_rrf_k: int = Field(default=60, ge=1)
    rag_min_similarity: float = Field(default=0.62, ge=0.0, le=1.0)
    rag_keyword_similarity_margin: float = Field(default=0.08, ge=0.0, le=1.0)
    rag_keyword_min_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    # Below this top similarity, a plain English query is rewritten once and retried.
    rag_rewrite_below_similarity: float = Field(default=0.68, ge=0.0, le=1.0)
    # Stricter gate for searches that use the rewritten query (see pipeline.py).
    rag_rewritten_min_similarity: float = Field(default=0.65, ge=0.0, le=1.0)
    rag_query_rewrite_enabled: bool = True

    # Cross-encoder reranking (local FlashRank model; downloaded once to the cache dir)
    rag_reranker: Literal["none", "flashrank"] = "flashrank"
    rag_reranker_model: str = "ms-marco-TinyBERT-L-2-v2"
    rag_reranker_max_length: int = Field(default=256, ge=64, le=512)
    rag_reranker_cache_dir: str = ".cache/flashrank"
    rag_rerank_candidates: int = Field(default=5, ge=1, le=20)
    rag_rerank_min_score: float = Field(default=0.02, ge=0.0, le=1.0)
    rag_rerank_prefilter_similarity: float = Field(default=0.50, ge=0.0, le=1.0)
    # Accept a chunk the reranker scored low when similarity alone is this strong.
    rag_rerank_bypass_similarity: float = Field(default=0.70, ge=0.0, le=1.0)

    # Receptionist agent / chat
    clinic_name: str = "the clinic"
    # Fixed emergency reply; empty = built-in trilingual default (Rescue 1122).
    emergency_response_text: str = ""
    receptionist_profile: Literal["fast", "balanced", "reasoning"] = "balanced"
    receptionist_max_output_tokens: int = Field(default=400, ge=64, le=2048)
    chat_history_messages: int = Field(default=6, ge=0, le=20)
    # Refresh the running summary after this many messages beyond the history window.
    chat_summary_every: int = Field(default=10, ge=2, le=100)
    doctor_directory_cache_seconds: float = Field(default=60.0, ge=0.0)

    # Scheduling (AI4)
    clinic_timezone: str = "Asia/Karachi"
    booking_lead_time_minutes: int = Field(default=120, ge=0)
    booking_horizon_days: int = Field(default=30, ge=1, le=365)
    scheduler_profile: Literal["fast", "balanced", "reasoning"] = "fast"
    # Router LLM is used only for messages the routing rules cannot classify.
    router_profile: Literal["fast", "balanced", "reasoning"] = "fast"
    # Staff schedule requests are richer (hours, ranges): extraction profile.
    staff_schedule_profile: Literal["fast", "balanced", "reasoning"] = "fast"
    # "postgres" writes real appointments (source='ai'); "memory" is a MOCK
    # with no doctors, for local runs without the web app's data.
    scheduling_backend: Literal["postgres", "memory"] = "postgres"
    # "postgres" stores chat in conversations/messages (needs migrations/002).
    conversation_store: Literal["postgres", "memory"] = "postgres"

    # Rate limits (0 disables a limit). In-memory: per server process.
    chat_limit_per_minute: int = Field(default=12, ge=0)
    chat_limit_per_day: int = Field(default=300, ge=0)
    ip_limit_per_minute: int = Field(default=60, ge=0)
    admin_limit_per_minute: int = Field(default=30, ge=0)
    # Only enable behind a proxy that sets X-Forwarded-For itself.
    trust_forwarded_for: bool = False

    # Supabase Auth: verified access tokens are cached briefly to avoid an
    # auth round-trip per request. Keep short so revocations take effect fast.
    auth_token_cache_seconds: float = Field(default=30.0, ge=0.0, le=300.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
