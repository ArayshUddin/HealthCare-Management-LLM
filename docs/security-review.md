# Security review: Clinic AI service

Scope: this repository (FastAPI AI service). Reviewed at the end of AI10.
Method: code review of every boundary below, automated dependency audit
(`pip-audit`), tests for each control, and live adversarial tests.

## Controls in place

| Area | Control | Evidence |
|---|---|---|
| Secrets | API keys, DB URL and Supabase secret are `SecretStr`, never logged or returned; key pools expose hashed ids only. `.env` is git- and docker-ignored. | `test_admin_status_requires_admin_and_never_exposes_keys`, provider error tests |
| Authentication | Every patient/staff/admin call verifies the Supabase access token with Supabase Auth (`/auth/v1/user`). Revoked sessions fail within the 30 s cache window. Forged tokens never reach Auth once the per-IP limit is hit. | `test_auth.py`, `test_ip_limit_applies_before_token_verification` |
| Authorisation | Identity, patient id and staff role come only from the verified token + database, never from request bodies. Conversations are owner-only (others get 404). Staff-only agent unreachable for patients (enforced in code after routing). Schedule changes re-check the role at apply time. Admin endpoints require `admin`. | `test_chat_api.py`, `test_router.py`, `test_schedule_admin.py`, `test_doctor_availability.py` |
| SQL injection | All values are bound parameters; f-strings only interpolate constant column lists/templates; full-text query terms are restricted to `\w+` tokens. | code review (grep of all SQL) |
| Prompt injection | Hidden PDF text dropped at ingestion; instruction-like chunks never retrieved; retrieved text, doctor data and summaries are tagged as data and escaped; injection-like patient messages refused before any LLM call; LLM outputs validated (numbers, emails, dosing, prompt echo, secrets). | `test_rag_parser_chunker.py`, `test_safety_layer.py`, live `test_safety_live.py` |
| LLM cannot act on its own | Every booking/cancel/reschedule/schedule change/handoff is executed by deterministic services after explicit confirmation; replies about them are templates filled from service results. | scheduler, handoff, schedule-admin tests |
| Medical safety | Emergency and medical-advice checks run before any LLM call; receptionist prompt forbids health guidance; dosing/medicine instructions blocked in output. | safety sets v1/v2, live safety test |
| Data minimisation | Patient responses carry no retrieval scores or provider details; logs carry ids, categories and timings, never message content; notifications/audit never include visit reasons; handoff reasons strip phone-like numbers. | code review, tests |
| Abuse | Rate limits per IP (before auth), per patient (minute + day), per admin; request size caps (1,000 chars); invisible/control characters stripped. | `test_chat_api.py`, `test_safety_layer.py` |
| Errors | Unhandled errors return a generic JSON 500 with a request id; no stack traces or exception text. | `test_unhandled_errors_return_generic_json_without_details` |
| Browser access | CORS off by default; only configured origins; bearer tokens (no cookies). API docs can be disabled (`API_DOCS_ENABLED=false`, default in the Docker image). | `test_production.py` |
| Database | AI-owned tables have RLS enabled with no policies (no browser access). | migrations 001/002 |
| Dependencies | `pip-audit`: 1 finding (pytest, test-only, PYSEC-2026-1845) fixed by requiring pytest >= 9.0.3; 0 known vulnerabilities after. | audit run |

## Residual risks and recommendations (before real patient use)

1. **Third-party LLMs see patient messages.** Chat text goes to Groq / Gemini /
   OpenRouter, currently on free tiers. Confirm each provider's data-processing
   terms (retention, training use) or move to paid tiers / a provider with a DPA
   before real patient data. Disable any provider that cannot meet this
   (remove its keys).
2. **Highly privileged database login.** The service connects with the
   database owner credentials (RLS is bypassed). Create a dedicated role with
   only what the service needs (read: doctors, schedule_windows, time_off,
   documents, patients.user_id/id, staff; write: appointments, conversations,
   messages, notifications, audit_logs, handoffs, knowledge_chunks,
   ai_conversation_state, documents.status/error; execute: replace_schedule,
   add_time_off, reschedule_appointment) and use it in `SUPABASE_DB_URL`.
3. **Rotate credentials before production.** Database password, Supabase secret
   key and LLM keys used during development should be replaced.
4. **In-memory controls are per process.** Rate limits and staff pending
   changes live in memory: run one worker (as the Dockerfile does) or move them
   to a shared store before scaling out.
5. **Pattern-based safety checks are not exhaustive.** The held-out set found 3
   missed emergency phrasings (since fixed). Keep adding real-world phrasings;
   the receptionist prompt and output checks are the second layer.
6. **Token verification cache (30 s).** A revoked session can be used for up
   to 30 s; lower `AUTH_TOKEN_CACHE_SECONDS` if that matters.
7. **Model download at build time.** The FlashRank model is fetched from
   Hugging Face during `docker build`; build in a trusted pipeline and keep the
   image, rather than downloading at runtime.
8. **Third-party deprecation warnings.** `langsmith` (pulled in by LangGraph)
   uses an API deprecated in Python 3.14; harmless now, watch on upgrades.
