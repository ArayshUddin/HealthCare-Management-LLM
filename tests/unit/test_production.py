"""AI10 production hardening: request ids, error handling, CORS, docs toggle,
JSON logs."""

import asyncio
import json
import logging

from fastapi import APIRouter
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.observability import JsonFormatter, RequestIdFilter, request_id_var
from app.main import create_app


def _get(app, path, headers=None, method="GET"):
    async def run():
        async with AsyncClient(transport=ASGITransport(app=app, raise_app_exceptions=False),
                               base_url="http://test") as client:
            return await client.request(method, path, headers=headers or {})

    return asyncio.run(run())


def test_every_response_has_a_request_id_and_valid_incoming_ids_are_reused() -> None:
    app = create_app(Settings(_env_file=None))
    generated = _get(app, "/api/v1/ai/health")
    assert len(generated.headers["x-request-id"]) == 32
    reused = _get(app, "/api/v1/ai/health", {"X-Request-ID": "web-req-12345"})
    assert reused.headers["x-request-id"] == "web-req-12345"
    junk = _get(app, "/api/v1/ai/health", {"X-Request-ID": "<script>alert(1)</script>"})
    assert junk.headers["x-request-id"] != "<script>alert(1)</script>"


def test_unhandled_errors_return_generic_json_without_details() -> None:
    app = create_app(Settings(_env_file=None))
    router = APIRouter()

    @router.get("/boom")
    async def boom():
        raise RuntimeError("secret internal detail: postgresql://user:pw@host")

    app.include_router(router)
    response = _get(app, "/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "Internal error. Please try again later."
    assert body["request_id"] == response.headers["x-request-id"]
    assert "secret" not in response.text and "postgresql" not in response.text


def test_docs_can_be_disabled() -> None:
    assert _get(create_app(Settings(_env_file=None)), "/docs").status_code == 200
    off = create_app(Settings(_env_file=None, api_docs_enabled=False))
    assert _get(off, "/docs").status_code == 404 and _get(off, "/openapi.json").status_code == 404


def test_cors_allows_only_configured_origins() -> None:
    app = create_app(Settings(_env_file=None, cors_origins="https://clinic.example"))
    preflight = {"Origin": "https://clinic.example", "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "authorization,content-type"}
    ok = _get(app, "/api/v1/ai/chat", preflight, method="OPTIONS")
    assert ok.headers.get("access-control-allow-origin") == "https://clinic.example"
    other = _get(app, "/api/v1/ai/chat", {**preflight, "Origin": "https://evil.example"}, method="OPTIONS")
    assert other.headers.get("access-control-allow-origin") is None
    assert "access-control-allow-origin" not in _get(create_app(Settings(_env_file=None)), "/api/v1/ai/health",
                                                     {"Origin": "https://clinic.example"}).headers


def test_json_log_lines_carry_the_request_id() -> None:
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, "routed agent=%s", ("scheduler",), None)
    token = request_id_var.set("abc12345")
    try:
        RequestIdFilter().filter(record)
    finally:
        request_id_var.reset(token)
    line = json.loads(JsonFormatter().format(record))
    assert line == {**line, "level": "INFO", "request_id": "abc12345", "message": "routed agent=scheduler"}
