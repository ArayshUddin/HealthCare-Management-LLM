import asyncio

from httpx import ASGITransport, AsyncClient, Response

from app.core.config import Settings
from app.main import create_app


def test_health_reports_unavailable_when_nothing_is_configured() -> None:
    app = create_app(Settings(_env_file=None))

    async def get_health() -> Response:
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                return await client.get("/api/v1/ai/health")

    response = asyncio.run(get_health())

    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "clinic-ai" and body["status"] == "unavailable"
    assert body["components"]["llm"] is False and body["components"]["database"] is False
