# Clinic AI service: architecture

## Place in the system

```
Browser ──> Next.js web app (separate repo) ──> Supabase (Postgres, Auth, Storage)
   │                                               ^
   └──(Bearer token)──> Clinic AI service ─────────┘  sync psycopg pool + Auth REST + Storage REST
                              │
                              └──> LLM providers: Groq, Gemini, OpenRouter (+ Gemini embeddings)
```

The web app owns patients, doctors, schedules, appointments, staff, handoffs UI
and notifications. This service owns the AI: chat agents, document search,
safety, and the AI tables `knowledge_chunks` and `ai_conversation_state`. It
writes to the web app's tables only through the same rules the web app uses
(e.g. `reschedule_appointment()`, `replace_schedule()`, `add_time_off()`), and
staff alerts for handoffs come from the web app's own trigger.

## Request flow (patient message)

```
POST /ai/chat
  -> request id + per-IP limit -> verify token (Supabase Auth, 30 s cache) -> patient id
  -> per-patient limits -> clean input (invisible chars, 1,000 cap)
  -> load conversation + ai_conversation_state (owner check)
  -> LangGraph turn:
       safety  (emergency / injection / medical advice / staff own the chat: fixed replies, no LLM)
       route   (rules first; one FAST call only for unclear messages)
       agent   receptionist | scheduler | handoff     (max 2 agent steps)
  -> save patient + AI messages and state (one transaction) -> response
```

| Component | Code | LLM use |
|---|---|---|
| Provider manager | `app/ai/llm/` | profiles FAST / BALANCED / REASONING; key pools, retries, circuit breakers, fallback across providers, usage counters |
| Document search (RAG) | `app/ai/rag/` | Gemini embeddings; optional FAST rewrite; local FlashRank rerank |
| Receptionist | `app/ai/agents/receptionist/` | one BALANCED call; output validated (numbers, emails, dosing, prompt echo, secrets) |
| Scheduler | `app/ai/agents/scheduler/`, `app/ai/scheduling/` | one FAST extraction call; state machine + scheduling service decide; fixed templates reply |
| Handoff | `app/ai/agents/handoff.py`, `app/ai/handoff/` | one FAST call for the staff-facing reason (fallback text if it fails) |
| Staff schedules | `app/ai/agents/doctor_availability/`, `app/ai/schedule_admin/` | one FAST extraction call; preview -> explicit choice -> apply |
| Safety | `app/ai/safety/` | none (deterministic) |
| Memory | `app/ai/conversations/`, `app/ai/memory/summarizer.py` | FAST summary every 10 messages beyond the 6-message window |
| Platform | `app/core/` | auth, rate limits, health, config, logging / request ids |

## Design principles

1. **LLMs understand; code decides.** Models extract, route unclear messages and
   phrase answers. Availability, ownership, permissions, bookings, schedule
   changes and handoffs are decided and executed by deterministic services.
2. **Explicit confirmation** before any write the patient or staff member asked for.
3. **Grounding.** Receptionist answers come only from retrieved documents and
   the doctor directory; numbers not in that evidence block the answer.
4. **Few tokens.** Rules first, small context budgets, FAST profile where possible,
   short replies need no LLM call.
5. **Degrade, don't fail.** Provider fallback; any agent error becomes a safe
   "temporarily unavailable" reply; health reports `degraded` vs `unavailable`.

## State

| What | Where | Survives restart |
|---|---|---|
| Chat history | `conversations`, `messages` (web app tables) | yes |
| Booking in progress, handoff offer, failure count, summary | `ai_conversation_state` (migration 002) | yes |
| Document chunks + embeddings | `knowledge_chunks` (migration 001) | yes |
| Staff pending schedule change (15 min) | process memory | no |
| Rate-limit counters, usage counters, token cache | process memory | no |

Process-memory state is why the service runs with **one worker**. Scaling out
needs a shared store (e.g. Redis) for these first.

## Why sync psycopg in threads

Async psycopg does not run on the Windows default (Proactor) event loop used in
development. Database calls use a `psycopg_pool.ConnectionPool` from worker
threads, which works the same on Linux in production.

More detail per feature: the [README](../README.md). Endpoints: [api.md](api.md).
Operations: [operations.md](operations.md). Security: [security-review.md](security-review.md).
