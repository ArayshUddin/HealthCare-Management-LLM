# Clinic AI service: API reference

Base path: `/api/v1`. All bodies are JSON. For the web engineer integrating the
Next.js app.

## Common rules

- **Auth.** Send the user's Supabase access token: `Authorization: Bearer <token>`.
  The service verifies it with Supabase Auth and looks up the patient
  (`patients.user_id`) or staff member (`staff`, active only). Patient and staff
  ids are never taken from the request body.
- **Request id.** Every response has an `X-Request-ID` header. Send your own
  (8-64 chars of `A-Z a-z 0-9 . _ -`) to correlate logs; otherwise one is generated.
- **Message length.** `message` is 1-1,000 characters.
- **CORS.** Browsers can call the service only from origins listed in `CORS_ORIGINS`.
  Calling from the Next.js server avoids CORS entirely.

### Errors

| Status | Body `detail` | When |
|---|---|---|
| 401 | `Missing bearer access token.` / `Invalid or expired access token.` | no or bad token (`WWW-Authenticate: Bearer`) |
| 403 | `A patient account is required.` | token valid, but no `patients` row with this `user_id` |
| 403 | `Staff access required.` / `Your role cannot perform this action.` | staff routes |
| 404 | `Conversation not found.` | unknown id **or** someone else's conversation |
| 422 | validation errors / `Message is empty.` | bad body, message empty after cleaning |
| 429 | `Too many requests. Please wait a moment and try again.` | rate limit; honour `Retry-After` (seconds) |
| 503 | `The assistant is temporarily unavailable. Please try again shortly.` | all LLM providers or the database failed; safe to retry |
| 500 | `{"detail": "Internal error. Please try again later.", "request_id": "..."}` | unexpected error; quote the request id when reporting |

Default limits (configurable): per IP 60/min (checked before the token), per
patient 12/min and 300/day, per staff/admin 30/min.

## Patient chat

### `POST /ai/chat`

Who: a signed-in patient. Omit `conversation_id` (or send `null`) to start a
conversation; send the returned id on every following message.

```json
{"conversation_id": null, "message": "Bachon ke doctor ki fees kitni hai?"}
```

```json
200
{
  "conversation_id": "7c1e...",
  "message_id": "a2f0...",
  "response": "Dr. Bilal Hussain (pediatrics) ki consultation fee PKR 3,000 hai.",
  "agent": "receptionist",
  "outcome": "answered",
  "language": "roman_ur",
  "handoff_required": false,
  "sources": [{"document_name": "Clinic fees", "heading": "Consultation fees"}],
  "appointment": null
}
```

| Field | Values |
|---|---|
| `agent` | `receptionist`, `scheduler`, `handoff`, `safety` |
| `outcome` | receptionist: `answered`, `ungrounded_blocked`, `safety_blocked`, `unavailable`; scheduler: `in_progress`, `booked`, `cancelled`, `rescheduled`, `listed`, `stopped`, `unavailable`; safety: `emergency`, `medical_advice_refused`, `injection_refused`; handoff: `handoff_created`, `handoff_exists`, `handoff_failed`, `awaiting_staff` (a message added while staff own the chat) |
| `language` | `en`, `ur`, `roman_ur` (reply language; render Urdu right-to-left) |
| `handoff_required` | `true` while staff own the conversation: show a "with clinic staff" state |
| `appointment` | set after `booked` / `cancelled` / `rescheduled`: `{id, reference, doctor_name, starts_at, ends_at, status}`. Refresh the patient's appointment list when present. |

Booking example (several turns; nothing is written until the patient says yes):

```
patient: I want to see a dermatologist next Monday
ai:      (slot list 1-5)                           outcome=in_progress
patient: 2
ai:      (summary) Shall I book it? (yes / no)     outcome=in_progress
patient: yes
ai:      Booked. Reference AH-40R7M ...            outcome=booked, appointment={...}
```

Treat `outcome` values you don't recognise as plain replies; new ones may be
added.

### `GET /ai/conversations?limit=20`

Who: patient. Their own conversations, newest first (`limit` 1-100).

```json
200 [{"id": "7c1e...", "status": "open", "created_at": "...", "updated_at": "..."}]
```

`status`: the web app's conversation status (`open`, `needs_human` while staff own it, ...).

### `GET /ai/conversations/{id}`

Who: owner only (others get 404).

```json
200 {"id": "7c1e...", "status": "open", "created_at": "...", "updated_at": "...",
     "messages": [{"id": "...", "sender_type": "patient", "content": "...", "created_at": "..."}]}
```

`sender_type`: `patient`, `ai`, `staff`, `system`.

## Staff chat

### `POST /ai/staff/chat`

Who: any active staff member. Schedule **changes** need role `admin` or
`schedule_manager`; others can view only. No conversation id: a pending change
is held per staff member for 15 minutes.

```json
{"message": "Change Dr. Ahmed's Friday schedule to 10 AM - 2 PM"}
```

```json
200
{"response": "Proposed change: ...\n2 booked appointments are affected:\n...\nReply 1 to apply and keep them, 2 to apply and cancel them, or NO to discard.",
 "agent": "doctor_availability", "outcome": "preview", "pending_change": true}
```

While `pending_change` is true, the next message should be `1`, `2`, `YES` or
`NO` (show these as buttons). `outcome` values (doctor_availability): `shown`,
`preview`, `applied`, `discarded`, `stale` (bookings changed since the preview;
a new preview is shown), `not_permitted`, `invalid`, `in_progress`, `stopped`,
`unavailable`; clinic questions come back from the receptionist (`answered`, ...).

## Admin

All need an active staff member with role `admin`.

### `GET /ai/admin/status`

Operational view: provider key pools (hashed ids, counts), circuit states,
usage per model profile (calls, tokens, fallbacks, failures), the last 20 provider
errors (category only), database and schema checks with warnings, knowledge base
and rate-limit settings. Never contains keys, prompts or patient messages.

### `POST /ai/rag/query`

Debug document search. Returns chunks with scores; never show to patients.

```json
{"query": "Clinic kitne baje band hota hai?", "history": []}
```

### `POST /ai/knowledge/documents/{document_id}/ingest?force=false`

(Re)index one uploaded document (`documents` row + file in the `knowledge`
bucket). 404 for an unknown document. `force=true` re-indexes an indexed one.

## Public

### `GET /ai/health`

No auth (per-IP limit). For load balancers and the status page.

```json
200 {"status": "degraded", "service": "clinic-ai",
     "components": {"llm": true, "database": true, "schema": false,
                    "knowledge_base": true, "patient_chat": true, "staff_chat": true}}
```

`ok`: everything up. `degraded`: chat works but something is missing (e.g.
`schema: false` = migration 002 not applied). `unavailable`: no LLM provider or
no database.

Interactive docs: `/docs` (only when `API_DOCS_ENABLED=true`, off in the Docker image).
