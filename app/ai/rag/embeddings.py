"""Embedding clients.

Gemini embeddings use the native ``batchEmbedContents`` endpoint because only it
supports task types (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY). Vectors are
L2-normalised: truncated Matryoshka outputs (e.g. 768 dims) are not unit length.
"""

from __future__ import annotations

import asyncio
import math
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

import httpx

from app.ai.llm.errors import LLMProviderError, NoAvailableAPIKeyError
from app.ai.llm.http_errors import raise_for_provider_status, transport_error
from app.ai.llm.key_pool import APIKeyPool, APIKeyPoolStatus, parse_api_keys
from app.ai.llm.retry import sleep_before_retry
from app.ai.rag.text import normalize_text
from app.core.config import Settings

EmbeddingTask = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "QUESTION_ANSWERING"]
MAX_INPUT_CHARS = 8000


class Embedder(Protocol):
    model: str
    dimensions: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class EmbeddingError(LLMProviderError):
    pass


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("Embedding vector has zero or invalid norm.")
    return [value / norm for value in vector]


class GeminiEmbedder:
    provider = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta/"

    def __init__(
        self,
        api_keys: list[str],
        *,
        model: str,
        dimensions: int,
        batch_size: int = 50,
        timeout_seconds: float = 30.0,
        max_attempts: int = 4,
        rate_limit_cooldown_seconds: float = 60.0,
        retry_base_delay_seconds: float = 0.5,
        retry_max_delay_seconds: float = 4.0,
        query_cache_size: int = 256,
        query_task: EmbeddingTask = "RETRIEVAL_QUERY",
        transport: httpx.AsyncBaseTransport | None = None,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.model = model
        self._query_task = query_task
        self.dimensions = dimensions
        self._batch_size = batch_size
        self._max_attempts = max_attempts
        self._cooldown = rate_limit_cooldown_seconds
        self._retry_base = retry_base_delay_seconds
        self._retry_max = retry_max_delay_seconds
        self._sleeper = sleeper
        self._key_pool = APIKeyPool(self.provider, api_keys)
        self._client = httpx.AsyncClient(
            base_url=self.base_url, timeout=timeout_seconds, transport=transport
        )
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = query_cache_size

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch, "RETRIEVAL_DOCUMENT"))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        key = normalize_text(text)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        (vector,) = await self._embed_batch([key], self._query_task)
        if self._cache_size:
            self._cache[key] = vector
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return vector

    async def key_status(self) -> APIKeyPoolStatus:
        return await self._key_pool.status()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _embed_batch(self, texts: list[str], task: EmbeddingTask) -> list[list[float]]:
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text[:MAX_INPUT_CHARS]}]},
                    "taskType": task,
                    "outputDimensionality": self.dimensions,
                }
                for text in texts
            ]
        }
        last_error: LLMProviderError | None = None
        for attempt in range(self._max_attempts):
            try:
                lease = await self._key_pool.acquire()
            except NoAvailableAPIKeyError as exc:
                wait = exc.retry_after_seconds
                if wait is None or wait > self._retry_max or attempt == self._max_attempts - 1:
                    raise
                last_error = exc
                await self._sleeper(wait)
                continue

            try:
                response = await self._client.post(
                    f"models/{self.model}:batchEmbedContents",
                    headers={"x-goog-api-key": lease.secret.get_secret_value()},
                    json=body,
                )
                await raise_for_provider_status(
                    self.provider,
                    response,
                    key_pool=self._key_pool,
                    key_id=lease.key_id,
                    rate_limit_cooldown_seconds=self._cooldown,
                )
                vectors = self._parse(response, expected=len(texts))
            except httpx.RequestError as exc:
                last_error = transport_error(self.provider, exc)
            except LLMProviderError as exc:
                if not exc.fallback_allowed:  # invalid request: retrying won't help
                    raise
                last_error = exc
                if exc.category in {"rate_limit", "invalid_credentials"}:
                    continue  # try the next key immediately
            else:
                await self._key_pool.mark_success(lease.key_id)
                return vectors

            if attempt < self._max_attempts - 1:
                await sleep_before_retry(
                    attempt,
                    base_seconds=self._retry_base,
                    max_seconds=self._retry_max,
                    sleeper=self._sleeper,
                )
        assert last_error is not None
        raise last_error

    def _parse(self, response: httpx.Response, *, expected: int) -> list[list[float]]:
        try:
            embeddings = response.json()["embeddings"]
            vectors = [l2_normalize([float(v) for v in item["values"]]) for item in embeddings]
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(
                self.provider,
                "malformed_response",
                "Embedding provider returned an invalid response.",
                retryable=True,
                fallback_allowed=True,
            ) from exc
        if len(vectors) != expected or any(len(v) != self.dimensions for v in vectors):
            raise EmbeddingError(
                self.provider,
                "malformed_response",
                "Embedding provider returned an unexpected vector count or dimension.",
                retryable=True,
                fallback_allowed=True,
            )
        return vectors


def create_embedder(settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> GeminiEmbedder | None:
    keys = parse_api_keys(settings.gemini_api_keys)
    if not keys or not settings.embedding_model:
        return None
    return GeminiEmbedder(
        keys,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
        max_attempts=settings.embedding_max_attempts,
        rate_limit_cooldown_seconds=settings.llm_key_rate_limit_cooldown_seconds,
        query_cache_size=settings.embedding_query_cache_size,
        query_task=settings.embedding_query_task,
        transport=transport,
    )
