# Clinic AI service: operations guide

## First deployment checklist

1. **Database migrations** (Supabase SQL editor, once each, in order):
   `migrations/001_knowledge_chunks.sql`, `migrations/002_ai_conversation_state.sql`.
   Until 002 is applied, `/ai/health` shows `degraded` with `schema: false` and
   chats cannot save booking progress.
2. **Patients linked to logins.** Patient chat needs `patients.user_id` set to the
   Supabase Auth user id (web app sign-up flow). Unlinked users get 403.
3. **Environment** (see `.env.example`): Supabase URL / keys / DB URL, at least one
   provider's keys and model ids, `CORS_ORIGINS` if browsers call the service
   directly, `ENVIRONMENT=production`.
4. **Database URL.** Use the Supabase **session pooler** connection string (IPv4).
   The direct `db.<project>.supabase.co` host is IPv6-only and fails on many hosts.
   Prefer a least-privilege role (see [security-review.md](security-review.md)).
5. **Rotate** every credential used during development.
6. **Index documents:** `python scripts/ingest_documents.py`.
7. Check `GET /api/v1/ai/health` is `ok`, then `GET /api/v1/ai/admin/status` as an admin.

## Docker

```powershell
docker build -t clinic-ai .
docker run -d --name clinic-ai -p 8000:8000 --env-file .env.production clinic-ai
```

The image runs as a non-root user with: `ENVIRONMENT=production`, `LOG_JSON=true`,
`API_DOCS_ENABLED=false`, the FlashRank model baked in, a health check on
`/api/v1/ai/health`, and **one uvicorn worker** (rate limits, staff pending
changes and usage counters are in memory). Put TLS and the public hostname on a
reverse proxy / platform load balancer. Set `TRUST_FORWARDED_FOR=true` only if
that proxy sets `X-Forwarded-For` itself, otherwise clients could fake their IP
for rate limiting.

## Logs

Production logs are one JSON object per line: `time, level, logger, message,
request_id` (+ exception type and trace for errors). Each request logs method,
route template, status and duration. Message text, tokens and keys are never
logged. To trace a user's report, ask for the `request_id` from the error body
or the `X-Request-ID` header and search for it.

## Troubleshooting

| Symptom | Check | Action |
|---|---|---|
| `/ai/health` `unavailable`, `llm: false` | admin status: `providers` circuits / key pools, `recent_errors` | keys revoked or quota spent: add or replace keys (comma-separated), restart; check model ids still exist |
| `unavailable`, `database: false` | admin status `database` | DB URL / password / pooler host; Supabase project paused |
| `degraded`, `schema: false` | admin status warnings list missing tables | apply migration 002 (or 001) |
| `degraded`, `knowledge_base: false` | startup log | Supabase or Gemini settings missing |
| Many 503 "temporarily unavailable" | `usage.failures`, `recent_errors` categories (`rate_limit`, `provider_quota_exhausted`, `invalid_credentials`, `provider_unavailable`, `timeout`, `invalid_request`, `malformed_response`) | quota / rate limit: add keys or a fallback provider; `invalid_credentials`: replace the key; `invalid_request`: model id wrong or retired; `timeout`: raise `LLM_<PROFILE>_TIMEOUT_SECONDS` |
| High `usage.fallbacks` | which profile falls back | primary provider is rate-limited; add keys or change `LLM_<PROFILE>_PROVIDER` |
| Answers say "I don't have that information" for things in a PDF | `POST /ai/rag/query` with the question | document not `indexed` (re-ingest), or wording far from the text; check `documents.error` for `failed` |
| Patient gets 403 "A patient account is required." | `patients.user_id` for that login | web app must link the patient row |
| 429 for legitimate users | `CHAT_LIMIT_PER_MINUTE` / `IP_LIMIT_PER_MINUTE` | many users behind one IP (clinic Wi-Fi): raise `IP_LIMIT_PER_MINUTE` |

## Provider failure and key rotation

- Each request tries the profile's provider, then `LLM_FALLBACK_PROVIDERS` in order.
  A key hitting a rate limit cools down for `LLM_KEY_RATE_LIMIT_COOLDOWN_SECONDS`;
  a provider failing `LLM_CIRCUIT_FAILURE_THRESHOLD` times in a row is skipped for
  `LLM_CIRCUIT_RECOVERY_SECONDS`.
- **Rotate a key:** add the new key to the comma-separated list, restart, confirm
  in admin status (key ids are hashes), then remove the old key and restart.
- Embeddings use Gemini only (no fallback provider): if every Gemini key is
  unavailable, clinic questions get the "temporarily unavailable" reply and new
  documents are marked `failed` ("Retry indexing later"; use `--retry-failed`).
  Booking, handoff and staff schedule chats still work through other providers.
  Keep at least two Gemini keys.

## Documents (re-indexing)

```powershell
python scripts/ingest_documents.py                   # all pending
python scripts/ingest_documents.py --retry-failed     # also retry failed ones
python scripts/ingest_documents.py --id <uuid> --force  # re-index one document
```

Or as an admin: `POST /api/v1/ai/knowledge/documents/{id}/ingest?force=true`.
Re-index after replacing a PDF, or after changing the embedding model or
`RAG_CHUNK_*` settings (then re-index everything).

## Tests and evaluation

```powershell
python -m pytest                                    # offline, no network, ~1 min
$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration -s   # real providers + Supabase, rolled back
python scripts/run_evaluations.py                   # held-out sets -> docs/evaluation-results.md (read-only)
```

Live tests never commit: every write runs in a transaction that is rolled back,
and the staff test always chooses "keep" for real bookings.

## Performance notes

- Typical patient answer ~3 s (search + one LLM call); routing rules handle about
  half of messages with no LLM call.
- If the repo is in a synced folder (OneDrive), exclude `.venv` and `.cache`:
  sync can slow test runs several-fold.
