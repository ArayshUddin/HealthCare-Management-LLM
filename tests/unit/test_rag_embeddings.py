import asyncio
import json
import math

import httpx
import pytest

from app.ai.llm.errors import LLMProviderError
from app.ai.rag.embeddings import GeminiEmbedder


async def _no_sleep(_: float) -> None:
    return None


def _embedder(handler, *, keys=("key-one", "key-two"), dims=4, batch_size=50, attempts=4) -> GeminiEmbedder:
    return GeminiEmbedder(
        list(keys),
        model="gemini-embedding-001",
        dimensions=dims,
        batch_size=batch_size,
        max_attempts=attempts,
        transport=httpx.MockTransport(handler),
        sleeper=_no_sleep,
    )


def _ok(request: httpx.Request, dims: int = 4) -> httpx.Response:
    count = len(json.loads(request.content)["requests"])
    return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0] + [0.0] * (dims - 2)}] * count})


def test_request_shape_task_type_and_normalisation() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok(request)

    async def run():
        embedder = _embedder(handler)
        docs = await embedder.embed_documents(["a", "b"])
        query = await embedder.embed_query("q")
        await embedder.aclose()
        return docs, query

    docs, query = asyncio.run(run())

    assert str(seen[0].url).endswith("/v1beta/models/gemini-embedding-001:batchEmbedContents")
    assert seen[0].headers["x-goog-api-key"] == "key-one"
    assert "authorization" not in seen[0].headers
    body = json.loads(seen[0].content)
    assert body["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert body["requests"][0]["outputDimensionality"] == 4
    assert body["requests"][0]["model"] == "models/gemini-embedding-001"
    assert json.loads(seen[1].content)["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert docs[0] == pytest.approx([0.6, 0.8, 0.0, 0.0])
    assert math.isclose(sum(v * v for v in query), 1.0)


def test_documents_are_batched() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sizes.append(len(json.loads(request.content)["requests"]))
        return _ok(request)

    async def run():
        embedder = _embedder(handler, batch_size=2)
        vectors = await embedder.embed_documents([str(i) for i in range(5)])
        await embedder.aclose()
        return vectors

    assert len(asyncio.run(run())) == 5
    assert sizes == [2, 2, 1]


def test_query_embeddings_are_cached() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok(request)

    async def run():
        embedder = _embedder(handler)
        await embedder.embed_query("Clinic hours?")
        await embedder.embed_query("  Clinic hours?  ")
        await embedder.aclose()

    asyncio.run(run())
    assert calls == 1


def test_rate_limited_key_rotates_to_next_key() -> None:
    keys_used: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys_used.append(request.headers["x-goog-api-key"])
        if request.headers["x-goog-api-key"] == "key-one":
            return httpx.Response(429, headers={"Retry-After": "30"})
        return _ok(request)

    async def run():
        embedder = _embedder(handler)
        vector = await embedder.embed_query("hello")
        status = await embedder.key_status()
        await embedder.aclose()
        return vector, status

    vector, status = asyncio.run(run())
    assert keys_used == ["key-one", "key-two"]
    assert len(vector) == 4
    assert status.cooling_down_keys == 1


def test_invalid_request_is_not_retried_and_hides_key() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"message": "bad"}})

    async def run():
        embedder = _embedder(handler)
        try:
            await embedder.embed_query("hello")
        finally:
            await embedder.aclose()

    with pytest.raises(LLMProviderError) as info:
        asyncio.run(run())
    assert calls == 1
    assert info.value.category == "invalid_request"
    assert "key-one" not in str(info.value)


def test_server_errors_retry_then_fail_with_bounded_attempts() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    async def run():
        embedder = _embedder(handler, attempts=3)
        try:
            await embedder.embed_query("hello")
        finally:
            await embedder.aclose()

    with pytest.raises(LLMProviderError) as info:
        asyncio.run(run())
    assert calls == 3
    assert info.value.category == "provider_unavailable"


def test_wrong_dimension_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _ok(request, dims=3)

    async def run():
        embedder = _embedder(handler, attempts=1)
        try:
            await embedder.embed_query("hello")
        finally:
            await embedder.aclose()

    with pytest.raises(LLMProviderError, match="unexpected vector count or dimension"):
        asyncio.run(run())
