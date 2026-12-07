# Clinic AI service (FastAPI). Build:  docker build -t clinic-ai .
# Run:    docker run --env-file .env.production -p 8000:8000 clinic-ai
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ENVIRONMENT=production \
    LOG_JSON=true \
    API_DOCS_ENABLED=false \
    RAG_RERANKER_CACHE_DIR=/app/.cache/flashrank

WORKDIR /app

# Dependencies first (better layer caching).
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install .

# Bake the reranker model into the image: no download on the first request.
RUN python -c "from flashrank import Ranker; Ranker(model_name='ms-marco-TinyBERT-L-2-v2', cache_dir='/app/.cache/flashrank')"

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import json,urllib.request,sys; s=json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ai/health', timeout=4))['status']; sys.exit(0 if s != 'unavailable' else 1)"

# ONE worker: rate limits and staff sessions are in-memory per process.
# Scale out only after moving them to a shared store (see docs/operations.md).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--no-server-header"]
