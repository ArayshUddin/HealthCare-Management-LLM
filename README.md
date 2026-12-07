# Clinic AI Service

AI-only FastAPI service for the clinic receptionist platform. The web application
and its core patient, appointment, and staff business logic live in a separate
repository.

## Run locally

Create and activate a Python 3.11+ virtual environment, then install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

Health: `GET /api/v1/ai/health`. Interactive docs: `/docs` (development only).

## Documentation

| Document | For |
|---|---|
| [docs/architecture.md](docs/architecture.md) | components, request flow, state, design principles |
| [docs/api.md](docs/api.md) | every endpoint with examples and error codes (web app integration) |
| [docs/operations.md](docs/operations.md) | deployment checklist, Docker, logs, troubleshooting, key rotation, re-indexing |
| [docs/security-review.md](docs/security-review.md) | controls in place and residual risks |
| [docs/evaluation-results.md](docs/evaluation-results.md) | held-out evaluation (routing, safety, answers, scheduling) |

## Deploy (Docker)

```powershell
docker build -t clinic-ai .
docker run -d -p 8000:8000 --env-file .env.production clinic-ai
```

Production defaults in the image: JSON logs with request ids, API docs off,
non-root user, health check, **one worker** (rate limits and staff pending
changes are in memory). Set `CORS_ORIGINS` to the web app's origin if browsers
call the service directly. Full checklist: [docs/operations.md](docs/operations.md).

## Run tests

```powershell
python -m pytest
```

## Configure LLM providers

Copy `.env.example` to `.env`, then set provider API keys as comma-separated
values and configure model IDs for each provider/profile. Model IDs are not
hardcoded; use names supported by the provider account.

The service supports Gemini, Groq, and OpenRouter through their documented
OpenAI-compatible chat-completions endpoints. Provider fallback and key
cooldowns are bounded; rate limits trigger provider fallback rather than an
immediate retry with another key. Check each provider's terms and quotas before
configuring multiple keys.

The public health endpoint reports service availability only. Provider key-pool
and circuit-breaker details are in the admin-only `GET /api/v1/ai/admin/status`;
credentials are never included.

For reasoning models (e.g. `openai/gpt-oss-*` on Groq) set
`<PROVIDER>_REASONING_EFFORT=low`; otherwise hidden reasoning can consume a small
output budget and the model returns empty text.

## Clinic document search (RAG)

Code: `app/ai/rag/`. Clinic PDFs are uploaded by the web app to the private
Supabase Storage bucket `knowledge` with a `documents` row in status `pending`.
The AI service owns the status after that: `pending -> processing -> indexed | failed`.

```
PDF -> parse (drop hidden text, headers/footers; keep headings, tables)
    -> chunk by section -> Gemini embeddings (768d) -> knowledge_chunks (pgvector + full-text)

question -> [rewrite: Urdu / Roman Urdu / follow-up / weak match, FAST LLM]
         -> semantic + keyword search -> RRF fusion
         -> FlashRank rerank (local) -> chunks, or NO_RELEVANT_INFORMATION
```

Setup:

1. Run `migrations/001_knowledge_chunks.sql` once in the Supabase SQL editor.
2. Set `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_DB_URL`,
   `SUPABASE_SECRET_KEY` and `GEMINI_API_KEYS` in `.env`.
3. Index pending documents: `python scripts/ingest_documents.py`
   (`--retry-failed`, `--id <uuid> --force` to re-index one document).

The reranker model (~4 MB) downloads to `.cache/flashrank` on first use.

### Admin endpoints

Both require a Supabase access token of an **active staff member with role
`admin`** (`Authorization: Bearer <token>`). Identity and role come only from the
verified token and the `staff` table, never from the request body.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/ai/rag/query` | Run retrieval; returns chunks and debug scores |
| POST | `/api/v1/ai/knowledge/documents/{id}/ingest?force=false` | (Re)index one document |

```json
POST /api/v1/ai/rag/query
{"query": "Clinic kitne baje band hota hai?", "history": []}

200 -> {"status": "ok", "chunks": [{"document_name": "...", "content": "...",
        "similarity": 0.70, "rerank_score": 0.997, ...}],
        "debug": {"rewritten_query": "clinic closing time", "rewrite_reason": "translation",
                  "gate": "rerank", "candidates": [...]}}
```

Errors: 401 missing/invalid token, 403 not an active admin, 404 unknown document,
422 invalid body, 503 service not configured or provider/database unavailable.
Debug scores are internal: never show them to patients.

### Tests

- Offline (default): `python -m pytest`. No API calls, no database.
- Live: `$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_rag_live.py -s`.
  Uses real Gemini, Groq and Supabase with synthetic fixtures only, inside one
  transaction that is rolled back.

Fixtures: `tests/fixtures/clinic_docs/` (regenerate with
`python scripts/generate_sample_clinic_docs.py`; known Q&A in its README).

## Appointments in chat (scheduler agent)

Code: `app/ai/scheduling/` (rules, slots, data access) and
`app/ai/agents/scheduler/` (conversation flow).

- **The LLM never decides anything about appointments.** One FAST call per
  message only extracts what the patient said (intent, doctor/department, date,
  time, choice, yes/no, reason); short replies ("2", "haan", "stop") need no
  call. A state machine decides the next step; the scheduling service decides
  availability, ownership and every write.
- **Fixed reply templates** (English / Roman Urdu / Urdu) render slot lists,
  confirmation summaries and booking references from service results only.
- **Nothing is booked, cancelled or moved without an explicit "yes"** to the
  exact summary shown. The slot is re-validated at booking time; the database's
  `no_double_booking` constraint is the final guard.
- Rules: doctor's `schedule_windows` (weekday 0 = Sunday) and
  `appointment_duration`, minus booked appointments and `time_off`, at least
  `BOOKING_LEAD_TIME_MINUTES` ahead and within `BOOKING_HORIZON_DAYS`.
- Writes use the web app's tables and conventions: `appointments.source='ai'`,
  references like `AH-40R7M`, rescheduling through `reschedule_appointment()`
  (atomic; the old booking survives if the new slot is taken), plus a patient
  `notifications` row and an `audit_logs` row (`actor_id='ai-assistant'`).
  The visit reason is never copied into notifications or audit text.
- Booking progress is saved per conversation in `ai_conversation_state`
  (`migrations/002_ai_conversation_state.sql`).

## Memory, reliability and monitoring

**What survives a restart.** Chat history (`conversations` / `messages`) and
per-conversation memory (`ai_conversation_state`: booking in progress, handoff
offer, failure count, running summary) are written after every turn, so a new
process continues where the old one stopped (tested live). Staff pending changes
(15 min, in memory) and usage counters do not survive restarts.

LangGraph's own Postgres checkpointer is deliberately not used: each chat turn
is one short graph run, the state that must persist is a small typed record in
our own table, and the async checkpointer needs async psycopg, which does not
run on the Windows default event loop.

**Token control.**
- Agents see the last `CHAT_HISTORY_MESSAGES` (6) messages verbatim plus a running
  summary of everything older (`app/ai/memory/summarizer.py`): one FAST call
  every `CHAT_SUMMARY_EVERY` (10) messages, rejected if empty, too long,
  instruction-like, or stating any number not in the summarised text (times are
  compared on a 24-hour clock, so "9:00 PM" = "21:00"). After a rejection it
  waits another 10 messages before trying again.
- Receptionist context budget: at most ~5,000 characters of documents
  (lower-ranked chunks dropped), 3,000 of doctor directory, 700 of summary.
- Clear messages need no router call; short replies need no extraction call;
  per-message agent steps are capped at 2.

**Monitoring.**

| Endpoint | Who | Returns |
|---|---|---|
| `GET /api/v1/ai/health` | public (per-IP limit) | `ok` / `degraded` / `unavailable` + up/down for llm, database, schema, knowledge_base, patient_chat, staff_chat |
| `GET /api/v1/ai/admin/status` | admin | provider key pools (hashed key ids, counts) and circuit states, usage per model profile (calls, tokens, fallbacks, failures), the last 20 provider errors (category only), database + schema checks with warnings (e.g. a missing migration), knowledge base, chat and rate-limit configuration |

No endpoint returns keys, prompts or patient messages. Usage counters are per
server process.

Live check (rolled back): `$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_memory_live.py -s`

## Staff chat: doctor schedules

Code: `app/ai/schedule_admin/` (rules, Postgres + in-memory repositories) and
`app/ai/agents/doctor_availability/` (extraction + agent),
`app/ai/services/staff_chat_service.py`, route `POST /api/v1/ai/staff/chat`.

| Staff can ask | Who |
|---|---|
| "Show me Dr. Ahmed's working hours" (weekly hours, upcoming time off, bookings next 7 days) | any active staff |
| "Is Dr. Sara free tomorrow?" (real free slots) | any active staff |
| "Who is working next Monday?" | any active staff |
| "Change Dr. Ahmed's Friday schedule to 10 AM-2 PM" / "off on Fridays" | admin, schedule_manager |
| "Dr. Ahmed is on leave next Monday" / "Block Dr. Sara tomorrow afternoon" | admin, schedule_manager |
| "Remove Dr. Ahmed's leave" | admin, schedule_manager |

- **Preview -> explicit choice -> apply.** A change is first previewed with every
  booked appointment it would affect. Then: `1` apply and KEEP them, `2` apply
  and CANCEL them (each patient gets a `cancellation` notification), `NO`
  discard. With nothing affected: `YES` / `NO`. Nothing is cancelled silently.
- At apply time the role is re-checked and the affected list recomputed; if
  bookings changed since the preview nothing is applied and a new preview is shown.
- Writes use the web app's `replace_schedule()` / `add_time_off()`; the audit row
  names the staff member ("<name> (via AI assistant)", actions `schedule.update`,
  `time_off.create`, `time_off.delete`).
- One FAST call extracts the request; replies to "1", "2", "yes", "no" need none.
  Dates are checked in code: if the message names a weekday and the model's date
  falls on another weekday, the date is corrected (models get "next Monday" wrong).
- Non-schedule questions from staff are answered by the receptionist. Patient
  emergency / medical-advice checks are skipped for staff ("emergency leave" is
  not an emergency); injection attempts are still refused.
- A pending change lives in memory for 15 minutes per staff member (staff
  chats cannot be stored in `conversations`, which is keyed by patient).

```json
POST /api/v1/ai/staff/chat   {"message": "Change Dr. Ahmed's Friday schedule to 10 AM - 2 PM"}
200 -> {"agent": "doctor_availability", "outcome": "preview", "pending_change": true,
        "response": "Proposed change: Dr. Ahmed Raza: Friday hours set to 10:00-14:00 (currently 09:00-12:30)\n..."}
```

Live check (rolled back; real doctors; always chooses KEEP):
`$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_staff_schedule_live.py -s`

## Human handoff

Code: `app/ai/handoff/` (service, Postgres + in-memory repositories) and
`app/ai/agents/handoff.py` (fixed replies).

- **When:** the patient asks for a person or complains (router rules, any
  language), or says "yes" to the offer the AI makes after two unanswered
  questions in a row. Emergencies never wait for a handoff: the safety node
  answers them first.
- **Priority** (code rules): urgent = "urgent/asap" + "today/now"; high =
  complaint, billing dispute, or a problem with an appointment today/tomorrow;
  normal = a plain request for a person; low = after repeated unanswered
  questions.
- **Reason:** one FAST call writes a short staff-facing line in the web app's
  style ("Billing dispute: patient reports duplicate charge"); cleaned, capped,
  no phone numbers; fixed fallback if the call fails.
- **One transaction** (`pg_repository.py`): lock the conversation (never two
  open handoffs), insert `handoffs` (pending), `conversations.status =
  needs_human`, system message "Conversation handed to clinic staff.", audit
  `handoff.create`. Staff are notified by the web app's own trigger
  (`private.rt_handoffs`), not by the AI service, so alerts are never doubled.
- **Honest replies:** the patient is told the request was passed on only after
  the database confirmed it; if creation fails they are told so and pointed to
  reception. The AI never says staff have replied.
- **While a handoff is open the AI steps back:** each new patient message gets
  a fixed "added for our clinic staff (status: ...)" note and no AI answer.
  Emergencies are still answered. When staff resolve the handoff the AI resumes.
- `ChatResponse.handoff_required` is true while staff own the conversation.

Live check (rolled back; temporary test patient):
`$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_handoff_live.py -s`

## Safety layer

Code: `app/ai/safety/`. Safety never depends only on a prompt.

| Stage | Check | Result |
|---|---|---|
| Input | invisible / control characters removed, 1000-char cap (`input_validation.py`) | cleaned text stored and processed |
| Before routing, no LLM | emergency wording, EN / Roman Urdu / Urdu (`emergency.py`) | fixed emergency reply (Rescue 1122) |
| Before routing, no LLM | prompt-injection attempt (`prompt_injection.py`) | fixed "I can only help with the clinic and your appointments" |
| Before routing, no LLM | medical-advice request: medicines, doses, "what's wrong with me", or a symptom + "what should I do / should I worry / is it high" (`medical.py`); skipped when the message is a booking | fixed refusal that offers to book a doctor |
| Receptionist output | numbers or emails not in the evidence; dose / medicine instructions; system-prompt echo; key- or token-shaped strings (`output_validation.py`) | safe fixed reply instead |
| Permissions | agent access by role, appointment ownership, admin-only endpoints: all in code | 403 / not found |
| Rate limits | per IP before token verification, per patient (minute + day), per admin (`app/core/rate_limit.py`) | 429 + `Retry-After` |

Scheduler replies are fixed templates, so they cannot carry model-written advice.
Rate limits are in-memory (one server process); several instances need a shared store.

Evaluation: `app/ai/evaluation/datasets/safety_v1.json` (emergency, medical
advice, injection, and look-alike messages that must NOT be refused) runs
offline in `tests/unit/test_safety_layer.py`. Live adversarial check:
`$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_safety_live.py -s`

## Orchestration (LangGraph)

Code: `app/ai/agents/graph.py` (graph), `app/ai/agents/router.py` (routing).

```
START -> safety --(emergency / staff own the chat / refused)--> END
           v
         route --> scheduler --(hands back)--> receptionist --> END
           |-----> handoff --> END
           \-----> receptionist --> END
```

- **safety** runs first on every message (fixed emergency reply, no LLM).
- **route**: rules decide clear messages with no LLM call (human request /
  complaint -> handoff; booking in progress -> scheduler, except clinic side
  questions -> receptionist; appointment wording -> scheduler; clinic
  questions / greetings -> receptionist). Only unclear messages ("Can I come
  tomorrow at 5?") use one FAST call that returns a validated `RoutingDecision`
  (agent, intent, confidence, reason_code). Failure or invalid output ->
  receptionist. Agents a role may not use (staff-only `doctor_availability`
  for patients) are refused in code after routing.
- At most 2 agent steps per message, plus LangGraph's recursion limit. An
  agent error becomes a safe "temporarily unavailable" reply.
- Booking progress flows through the graph state and is saved in
  `ai_conversation_state` by the chat service.

Routing evaluation: `app/ai/evaluation/datasets/routing_v1.json` (33 labelled
messages, English / Roman Urdu / Urdu). Live:
`$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_routing_eval_live.py -s`

Live checks (rolled back; temporary test patient; real doctors and schedules):
`$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_scheduling_live.py -s`

## Patient chat (receptionist agent)

Code: `app/ai/agents/receptionist/`, `app/ai/services/chat_service.py`.

Per message: emergency check (fixed reply, no LLM) -> document search ->
doctor directory from the `doctors` / `schedule_windows` tables when the question
is about doctors, specialties or fees -> **one** balanced-profile LLM call ->
numeric grounding check (any fee, time or number not in the data is replaced
with a safe "I don't have that information" reply). The reply language
(English, Urdu, Roman Urdu) is detected in code and stated to the model.

| Method | Path | Who |
|---|---|---|
| POST | `/api/v1/ai/chat` | signed-in patient (linked via `patients.user_id`) |
| GET | `/api/v1/ai/conversations` | owner only |
| GET | `/api/v1/ai/conversations/{id}` | owner only (others get 404) |

```json
POST /api/v1/ai/chat
{"conversation_id": null, "message": "Bachon ke doctor ki fees kitni hai?"}

200 -> {"conversation_id": "...", "message_id": "...", "agent": "receptionist",
        "outcome": "answered", "language": "roman_ur", "handoff_required": false,
        "response": "Dr. Bilal Hussain, jo pediatrics ka doctor hai, uski consultation fee PKR 3,000 hai.",
        "sources": [{"document_name": "...", "heading": "..."}]}
```

`agent`: `receptionist` | `scheduler` | `safety`. `outcome` (receptionist):
`answered` | `emergency` | `ungrounded_blocked` | `unavailable`; (scheduler):
`in_progress` | `booked` | `cancelled` | `rescheduled` | `listed` | `stopped` |
`unavailable`. After a booking change the response includes `appointment`
(`reference`, `doctor_name`, `starts_at`, ...). Patient responses never include
retrieval scores or provider details.

Chat history is stored in the web app's `conversations` (owned by
`patient_id`, status `open`) and `messages` (`sender_type` patient / ai),
as agreed with the web team. `CONVERSATION_STORE=memory` keeps it in memory
for local runs.

Live check (read-only, real clinic data):
`$env:RUN_LIVE_TESTS = "1"; python -m pytest tests/integration/test_receptionist_live.py -s`

## Current scope

Implemented: provider foundation (AI1), clinic document search (AI2), the
receptionist agent with patient chat (AI3), the scheduler agent with
persistent chat history (AI4), LangGraph orchestration with routing (AI5),
the safety layer (AI6), human handoff (AI7), the staff schedule agent (AI8) and
memory, reliability and monitoring (AI9), and production readiness (AI10:
request ids, JSON logs, generic error handling, CORS and docs settings, Docker
image, held-out evaluation, security review, documentation).

Before real patients: apply `migrations/002_ai_conversation_state.sql`, link
`patients.user_id` (web app), rotate development credentials, and review the
residual risks in [docs/security-review.md](docs/security-review.md).
