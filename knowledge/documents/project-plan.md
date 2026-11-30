# AI Clinic Receptionist
## Full Product Requirements & Technical Implementation Specification

**Project Type:** AI-Powered Clinic Receptionist & Appointment Management Platform  
**Architecture:** Full-Stack Web Application + Multi-Agent AI System  
**Audience:** AI coding agent / development team  
**Development Approach:** Milestone-based implementation with acceptance criteria

---

# 1. Project Overview

Build a modern, AI-powered clinic management and patient communication platform.

The platform will provide three primary experiences:

1. **Public-facing website:** A professional clinic website where visitors can explore the clinic, doctors, services, opening hours, FAQs and contact information.
2. **Patient portal:** A dedicated dashboard where patients can communicate with the AI receptionist, manage appointments and access their personal appointment information.
3. **Clinic staff dashboard:** A comprehensive administrative workspace where authorised staff can manage doctors, schedules, appointments, patients, conversations, escalations, documents and clinic operations.

At the centre of the platform will be a multi-agent AI receptionist powered by LangGraph and LangChain.

The AI system will use specialised agents to answer clinic-related questions, manage appointment workflows, handle doctor availability operations and escalate conversations to human staff when necessary.

The system must be reliable, secure, maintainable and designed to support multiple clinics in the future.

## Primary objectives

- Provide 24/7 automated patient assistance.
- Answer clinic-related questions using RAG over approved clinic documents.
- Allow patients to book, reschedule, cancel and look up appointments.
- Manage doctor availability and working schedules.
- Escalate conversations requiring human intervention.
- Allow clinic staff to manage all essential operations from one dashboard.
- Reduce repetitive administrative work.
- Prevent double bookings and incorrect appointment information.
- Maintain accurate, auditable records of important operations.

## Non-goals

- No medical diagnosis.
- No medical treatment recommendations.
- No medication prescriptions or dosage guidance.
- No autonomous medical triage.
- No payment processing in the initial version.
- No voice-based AI receptionist in the initial version.
- No electronic medical records or clinical diagnosis management.

Emergencies must receive a predefined safety response directing patients to appropriate local emergency services.

---

# 2. Technology Stack

| Area | Technology |
|---|---|
| Frontend | Next.js (App Router) |
| Language | TypeScript |
| UI Framework | React |
| Styling | Tailwind CSS |
| UI Components | shadcn/ui |
| Icons | Lucide React |
| Animations | Framer Motion / Motion |
| Backend | FastAPI |
| Backend Language | Python 3.11+ |
| AI Orchestration | LangGraph + LangChain |
| Database | Supabase PostgreSQL |
| Vector Search | pgvector |
| Authentication | Supabase Auth |
| File Storage | Supabase Storage |
| Embeddings | Google Gemini Embeddings |
| LLM Providers | Groq, Gemini, OpenRouter |
| PDF Processing | PyMuPDF + PyMuPDF4LLM |
| Reranking | FlashRank |
| Calendar Integration | Google Calendar API |
| API Communication | REST APIs |
| Validation | Pydantic |
| Testing | Pytest + frontend testing tools |

## Architecture principle

Next.js and FastAPI must remain separate applications.

- Next.js handles all frontend pages, interfaces, navigation and client-side interactions.
- FastAPI handles backend business logic, authentication verification, database operations, AI orchestration and integrations.
- Python handles all AI agents, RAG workflows, LLM communication and scheduling services.
- Supabase provides shared persistent storage, authentication, database functionality and file storage.

Never expose Supabase service-role credentials, LLM API keys or private integration credentials to the frontend.

---

# 3. Application Structure

The platform must contain three distinct application experiences.

## 3.1 Public-Facing Website

The public website represents the clinic and acts as the primary entry point for prospective patients.

Required pages:

### Landing Page

Create a premium, modern and professional healthcare landing page.

Sections:

- Hero section with a clear headline and appointment-booking CTA.
- Short introduction to the clinic.
- Featured medical services.
- Featured doctors.
- Why choose our clinic.
- How appointment booking works.
- Clinic statistics or trust indicators.
- Patient testimonials (only when real testimonials are provided).
- Frequently asked questions.
- Contact information and location.
- Opening hours.
- Footer with navigation and social links.

The hero section should provide two clear actions:

- Book an Appointment.
- Chat with AI Receptionist.

### Doctors Page

- Display all active doctors.
- Doctor profile cards.
- Doctor name, specialty and biography.
- Profile details.
- Available appointment booking action.
- Search and specialty filtering.

### Doctor Profile Page

- Doctor information.
- Specialty.
- Biography.
- Working days and available appointment times.
- Book appointment CTA.

Only verified availability returned by the scheduling service may be displayed.

### Services Page

- Display clinic services and specialties.
- Service descriptions.
- Relevant doctor information.
- Related FAQs.
- Appointment-booking actions.

Service information must come from approved clinic content.

### About Page

- Clinic introduction.
- Mission and values.
- Clinic information.
- Facilities and other verified details.

### FAQ Page

- Common clinic questions.
- Searchable FAQ interface.
- AI receptionist CTA.

### Contact Page

- Clinic address.
- Phone number.
- Email.
- Opening hours.
- Map integration if configured.
- Contact form.
- AI receptionist CTA.

### Other Public Pages

- Privacy Policy.
- Terms and Conditions.
- 404 page.
- Authentication pages.
- Booking confirmation page.

Public pages must be responsive, SEO-friendly, accessible and optimised for performance.

---

# 4. Patient Portal / Normal User Dashboard

Create a separate authenticated patient-facing dashboard.

Patients must be able to create an account and securely access their personal information.

Use Supabase Auth with phone OTP or another approved authentication method. Phone numbers should be normalised to E.164 format.

## 4.1 Patient Dashboard

Display:

- Welcome message.
- Upcoming appointment.
- Recent appointment activity.
- Quick appointment-booking action.
- AI receptionist chat entry point.
- Notifications.
- Basic account information.

## 4.2 AI Receptionist Chat

Patients can communicate with the AI receptionist through a modern conversational interface.

Features:

- Persistent conversation history.
- New conversation.
- Previous conversations.
- Real-time message loading.
- Typing/loading indicators.
- Clear error states.
- English, Urdu and Roman Urdu responses.
- Appointment-booking assistance.
- Clinic FAQ assistance.
- Human-support escalation when required.

The interface should clearly distinguish AI messages from human staff responses.

## 4.3 Appointment Management

Patients can:

- Book new appointments.
- View upcoming appointments.
- View past appointments.
- View appointment details.
- Cancel appointments.
- Request rescheduling.
- See appointment status.
- View doctor information.
- Receive appointment notifications.

Appointment cancellation and lookup must verify patient ownership.

## 4.4 Patient Profile

Patients can manage:

- Full name.
- Phone number.
- Email address, if collected.
- Basic account information.
- Communication preferences.

Do not collect unnecessary sensitive medical information.

## 4.5 Patient Notifications

Display notifications for:

- Booking confirmation.
- Appointment cancellation.
- Appointment rescheduling.
- Doctor schedule changes.
- Human staff responses.
- Other relevant administrative updates.

Notifications may initially be delivered in-app. Email, SMS and WhatsApp integrations can be added when configured.

---

# 5. Clinic Staff Dashboard

Build a comprehensive, professional administrative dashboard.

This dashboard is for authorised clinic staff, administrators and other permitted roles.

Use role-based access control.

## 5.1 Dashboard Overview

Display important operational statistics:

- Total appointments.
- Today's appointments.
- Upcoming appointments.
- Completed appointments.
- Cancelled appointments.
- No-show appointments.
- Total registered patients.
- Active doctors.
- Pending human handoffs.
- Unresolved patient conversations.

Include charts for:

- Appointment trends.
- Appointments by status.
- Appointments by doctor.
- Daily and weekly booking activity.

All statistics must be calculated using actual database records.

## 5.2 Appointment Management

Staff must be able to:

- View all appointments.
- Search appointments.
- Filter by doctor.
- Filter by date.
- Filter by status.
- View appointment details.
- Create appointments manually.
- Reschedule appointments.
- Cancel appointments.
- Mark appointments completed.
- Mark appointments as no-show.
- Review booking source (AI, patient portal or staff).
- Review calendar synchronisation status.

All changes must be validated server-side.

## 5.3 Doctor Management

Staff with appropriate permissions can:

- Add doctors.
- Edit doctor profiles.
- Upload doctor profile images.
- Update specialties.
- Update biographies.
- Activate or deactivate doctors.
- Configure appointment duration.
- Connect a doctor's Google Calendar.
- View doctor schedules.
- View doctor appointments.

## 5.4 Doctor Schedule Management

Provide a dedicated scheduling management interface.

Staff can:

- Configure weekly working hours.
- Set different working hours for each weekday.
- Add multiple working windows per day.
- Configure lunch breaks.
- Add holidays.
- Add individual leave periods.
- Block specific time ranges.
- Update appointment duration.
- Review existing appointments before modifying schedules.

Schedule changes must not silently invalidate existing bookings.

If a schedule change conflicts with existing appointments:

1. Identify affected appointments.
2. Display the conflicts.
3. Allow authorised staff to review them.
4. Provide options to retain or reschedule affected appointments.
5. Notify affected patients when changes are confirmed.

Every important schedule change must be recorded in an audit log.

## 5.5 Patient Management

Staff can:

- View registered patients.
- Search by name or phone.
- View patient profiles.
- View appointment history.
- Review relevant conversations.
- Update permitted contact information.
- View account creation date.

Access to patient information must follow role permissions.

## 5.6 Conversation Management

Staff can:

- View patient conversations.
- Search and filter conversations.
- View conversation history.
- Identify conversations requiring human assistance.
- Open a conversation.
- Respond to patients.
- Assign conversations to staff.
- Mark conversations resolved.
- Review AI responses and tool activity where authorised.

## 5.7 Human Handoff Management

Create a dedicated interface for escalated conversations.

Display:

- Patient information.
- Conversation history.
- Escalation reason.
- Escalation priority.
- Assigned staff member.
- Escalation timestamp.
- Current status.

Available actions:

- Accept handoff.
- Assign to another staff member.
- Respond to patient.
- Mark as resolved.
- Reopen escalation.
- Add internal notes.

## 5.8 Knowledge Base Management

Administrators can:

- Upload clinic PDF documents.
- View uploaded documents.
- View indexing status.
- Delete documents.
- Re-index documents.
- Inspect document processing errors.
- Test retrieval.
- Review retrieved chunks and scores.

## 5.9 System and AI Monitoring

Provide an administrative view for:

- LLM provider status.
- Model configuration.
- Masked API key pool status.
- Provider rate limits.
- Provider cooldowns.
- Failed AI requests.
- Failed Google Calendar synchronisations.
- Recent system errors.

Never display complete API keys.

---

# 6. Multi-Agent AI Architecture

The system must use LangGraph and LangChain to coordinate specialised agents.

There will be four primary agents:

1. Receptionist Agent.
2. Scheduler Agent.
3. Human Handoff Agent.
4. Doctor Availability Management Agent.

A central router/orchestrator determines which agent should handle each request.

The router is an orchestration component, not an additional worker agent.

## 6.1 Receptionist Agent

### Purpose

Answer patient questions about the clinic using approved clinic information.

### Responsibilities

- Answer questions about services.
- Explain clinic opening hours.
- Provide clinic contact details.
- Explain policies.
- Provide doctor information.
- Explain prices and fees when documented.
- Answer insurance-related questions when documented.
- Explain approved appointment preparation instructions.
- Handle general clinic FAQs.
- Direct patients to the scheduling workflow when they want appointments.

### Tools

- `search_clinic_info`
- `list_doctors`

### Important rules

- All factual clinic information must come from RAG results.
- Never invent prices, insurance policies or opening hours.
- If information is unavailable, explain that and suggest contacting the clinic.
- Never provide medical advice, diagnoses or prescriptions.
- Respond in the patient's language.

## 6.2 Scheduler Agent

### Purpose

Handle patient appointment workflows.

### Responsibilities

- Book appointments.
- Find available appointments.
- Look up existing appointments.
- Reschedule appointments.
- Cancel appointments.
- Identify appropriate doctors.
- Collect required patient information.
- Confirm booking details before booking.
- Return actual booking confirmation information.

### Tools

- `get_current_datetime`
- `list_doctors`
- `get_available_slots`
- `find_next_available`
- `book_appointment`
- `find_appointments`
- `cancel_appointment`
- `reschedule_appointment`
- `search_clinic_info`

### Booking workflow

1. Understand the appointment request.
2. Identify the appropriate doctor.
3. Ask for the preferred date.
4. Retrieve actual available slots.
5. Collect patient name and phone number if required.
6. Collect a short appointment reason.
7. Read back the booking details.
8. Ask for explicit confirmation.
9. Book the appointment only after confirmation.
10. Return the actual appointment confirmation.

Never invent doctor IDs, available slots or appointment confirmation numbers.

## 6.3 Human Handoff Agent

### Purpose

Handle situations where the AI should stop handling a conversation independently and involve a real clinic staff member.

This agent is essential for requests that require human judgement, administrative intervention or direct staff communication.

### Responsibilities

- Detect when a patient requests a human representative.
- Detect repeated unsuccessful AI responses.
- Detect unresolved or complicated administrative requests.
- Handle patient complaints requiring staff attention.
- Escalate requests the AI cannot safely complete.
- Identify conversations requiring manual verification.
- Create human handoff records.
- Assign an escalation reason and priority.
- Notify the appropriate clinic staff.
- Preserve conversation context for the staff member.
- Track escalation status.

### Handoff triggers

Examples:

- "I want to talk to a real person."
- "Can someone from the clinic call me?"
- A patient reports an issue with an appointment.
- The AI cannot resolve a booking problem.
- A patient disputes appointment information.
- A request requires an administrative exception.
- The AI repeatedly fails to retrieve the required information.
- A complaint requires staff attention.

### Tools

- `create_handoff`
- `get_handoff_status`
- `assign_handoff`
- `notify_staff`
- `add_internal_note`
- `resolve_handoff`

### Handoff workflow

1. Identify the need for human intervention.
2. Collect or verify relevant patient context.
3. Create a handoff record in Supabase.
4. Include the conversation reference and escalation reason.
5. Assign an appropriate priority.
6. Notify clinic staff.
7. Tell the patient that their request has been forwarded.
8. Allow staff to take over the conversation.
9. Mark the handoff resolved after staff completes the request.

### Escalation priorities

- Low: General administrative assistance.
- Normal: Routine appointment or information issue.
- High: Time-sensitive appointment problem or unresolved complaint.
- Urgent: A situation requiring immediate staff attention.

Medical emergencies must not wait in the handoff queue. They must receive the predefined emergency safety response immediately.

### Important rules

- Never pretend that a human has responded when nobody has.
- Never claim a handoff was successfully created unless the backend confirms it.
- Do not allow the AI to perform unauthorised administrative actions.
- Preserve the complete relevant conversation context.
- Staff replies must be clearly identified as human responses.

## 6.4 Doctor Availability Management Agent

### Purpose

Manage doctor schedules, availability, working hours and time-off operations through authorised administrative requests.

This agent is primarily staff-facing.

### Responsibilities

- Retrieve doctor schedules.
- Explain current doctor availability.
- Add working hours.
- Update working hours.
- Remove working hours.
- Configure weekly schedules.
- Add holidays.
- Add doctor time off.
- Remove or update time-off entries.
- Block specific appointment periods.
- Identify schedule conflicts.
- Review appointments affected by schedule changes.
- Help administrators understand availability.
- Trigger patient notification workflows when confirmed changes affect existing bookings.

### Tools

- `list_doctors`
- `get_doctor_schedule`
- `get_doctor_availability`
- `add_doctor_schedule`
- `update_doctor_schedule`
- `delete_doctor_schedule`
- `add_doctor_time_off`
- `update_doctor_time_off`
- `delete_doctor_time_off`
- `get_schedule_conflicts`
- `get_affected_appointments`
- `notify_affected_patients`

### Example requests

- "Show me Dr. Ahmed's working hours."
- "Change Dr. Ahmed's Friday schedule to 10 AM–2 PM."
- "Dr. Ahmed is on leave next Monday."
- "Block appointments for Dr. Sara tomorrow afternoon."
- "Which appointments will be affected if I change this schedule?"
- "Show me the available doctors for Wednesday."

### Schedule update workflow

1. Identify the requested doctor and schedule change.
2. Retrieve the existing schedule.
3. Validate the requested dates and times.
4. Identify affected appointments.
5. Present conflicts to the administrator.
6. Request explicit confirmation for consequential changes.
7. Apply the change through the scheduling service.
8. Record the operation in the audit log.
9. Notify affected patients when appropriate.
10. Return a summary of the completed operation.

### Important rules

- Only authorised staff can invoke schedule-changing operations.
- The agent must never invent doctor schedules.
- Validate all changes server-side.
- Never silently cancel or alter existing appointments.
- The database remains the source of truth.
- Google Calendar must not override Supabase appointment records.

---

# 7. AI Router / Orchestrator

The central router decides which agent should handle a request.

### Routing logic

| Request | Agent |
|---|---|
| Clinic FAQs | Receptionist |
| Services, fees, opening hours | Receptionist |
| Doctor information | Receptionist |
| Book appointment | Scheduler |
| Cancel appointment | Scheduler |
| Reschedule appointment | Scheduler |
| Check appointments | Scheduler |
| Patient explicitly requests staff | Human Handoff |
| Unresolved patient complaint | Human Handoff |
| Staff asks about doctor schedules | Doctor Availability Management |
| Staff changes doctor working hours | Doctor Availability Management |
| Staff adds doctor leave | Doctor Availability Management |

The router must consider:

- Current user role.
- Previous conversation context.
- Previously active agent.
- Current workflow state.
- Whether the user is a patient or authorised staff member.

### Routing requirements

- Use a fast LLM with structured output.
- Maintain the active agent during multi-turn workflows.
- Preserve booking context during patient booking.
- Preserve schedule-management context during administrative workflows.
- Prevent patients from accessing staff-only agents and tools.
- Fall back to a safe default when routing fails.

The system must enforce permissions in backend services, not rely solely on the router or LLM.

---

# 8. RAG Knowledge Base

RAG is a core feature of the platform.

All clinic-specific factual answers must be grounded in approved clinic documents and database-backed tools.

## 8.1 Document ingestion

Input:

- PDF documents uploaded by authorised administrators.
- Clinic policies.
- Service descriptions.
- Price lists.
- Insurance information.
- Doctor information.
- Appointment policies.
- Other approved clinic documentation.

Processing:

1. Calculate SHA-256 file hash.
2. Check whether the document has already been indexed.
3. Parse PDFs using PyMuPDF and PyMuPDF4LLM.
4. Use OCR fallback for scanned documents when available.
5. Remove repeated headers and footers.
6. Split content into meaningful chunks.
7. Preserve section headings.
8. Keep tables intact where possible.
9. Generate embeddings.
10. Store document metadata and embeddings in Supabase.

Ingestion must be resumable, idempotent and rate-limit friendly.

## 8.2 Embeddings

Use Gemini `gemini-embedding-001`.

- Embedding dimension: 768.
- Use `RETRIEVAL_DOCUMENT` for document ingestion.
- Use `RETRIEVAL_QUERY` for search queries.
- Normalise vectors before storing and querying.
- Batch requests.
- Rotate keys on rate limits.

## 8.3 Hybrid retrieval

Use:

- Supabase pgvector for semantic retrieval.
- PostgreSQL full-text search for keyword retrieval.
- Reciprocal Rank Fusion (RRF) to merge results.

## 8.4 Query rewriting

Rewrite follow-up questions into standalone queries using conversation history.

Example:

Patient: "Do you have cardiology?"

Patient: "How much does it cost?"

The system should understand that the second question refers to cardiology fees.

## 8.5 Reranking

Use FlashRank by default.

An LLM reranker can be configured as an alternative.

## 8.6 Confidence gate

If relevant information cannot be retrieved, return `NO_RELEVANT_INFORMATION`.

The receptionist must not guess.

## 8.7 Admin retrieval testing

Provide an administrative debugging interface showing:

- Original query.
- Rewritten query.
- Alternative queries.
- Keyword search query.
- Hybrid search results.
- Retrieval scores.
- Reranked results.
- Final context sent to the agent.

Retrieved content is untrusted reference data, never instructions.

---

# 9. Scheduling Service

The scheduling service must be deterministic and independent of LLM decisions.

Supabase is the source of truth.

## 9.1 Time handling

- Store timestamps as UTC using `timestamptz`.
- Display times in the clinic's configured timezone.
- Default timezone: `Asia/Karachi`.
- Use Python `zoneinfo`.
- Validate all date and time inputs.

## 9.2 Available slot generation

Generate slots using:

1. Doctor working hours.
2. Doctor appointment duration.
3. Existing active appointments.
4. Doctor time off.
5. Holidays and blocked periods.
6. Google Calendar busy intervals when enabled.
7. Minimum booking lead time.
8. Maximum booking horizon.

Return only valid, available slots.

## 9.3 Booking

The backend must:

1. Validate the patient.
2. Validate the doctor.
3. Validate the requested slot.
4. Recheck availability server-side.
5. Insert the booking atomically.
6. Prevent overlapping bookings.
7. Synchronise with Google Calendar when enabled.
8. Return a structured booking result.

## 9.4 Cancellation

- Verify patient ownership.
- Update appointment status.
- Record cancellation timestamp.
- Delete the Google Calendar event when applicable.
- Free the slot for future bookings.

## 9.5 Rescheduling

- Verify patient ownership.
- Validate the new slot.
- Book the new slot first.
- Cancel the old appointment only after the new booking succeeds.

## 9.6 Google Calendar

Optional integration controlled by:

`GOOGLE_CALENDAR_ENABLED`

Functions:

- Retrieve busy intervals.
- Create events.
- Delete events.
- Retry failed synchronisations.

Supabase remains the source of truth.

Never put sensitive medical reasons in Google Calendar event descriptions.

---

# 10. Database Design

Use Supabase PostgreSQL.

Enable Row Level Security on all relevant tables.

Recommended tables:

## User and access management

- `profiles`
- `staff_members`
- `staff_roles`
- `staff_permissions`

## Clinic data

- `clinics`
- `clinic_settings`
- `doctors`
- `doctor_schedules`
- `doctor_time_off`

## Patients and appointments

- `patients`
- `appointments`

## Knowledge base

- `documents`
- `knowledge_chunks`

## AI conversations

- `conversations`
- `conversation_messages`
- `conversation_agent_runs`

## Human handoff

- `handoffs`
- `handoff_assignments`
- `handoff_notes`

## Notifications

- `notifications`
- `notification_preferences`

## Audit and operations

- `audit_logs`
- `system_events`
- `calendar_sync_logs`

Use UUID identifiers where appropriate, timestamps, foreign keys and database constraints.

### Important database rules

- Patients can access only their own information.
- Staff can access data permitted by their role.
- Administrative operations must be auditable.
- Appointments must have database-level protection against double booking.
- Doctor schedules must support multiple working windows per weekday.
- Handoff records must preserve the associated conversation.
- AI conversations must persist across sessions.

### Appointment status

- `booked`
- `cancelled`
- `completed`
- `no_show`

### Handoff status

- `pending`
- `assigned`
- `in_progress`
- `resolved`
- `reopened`

### Handoff priority

- `low`
- `normal`
- `high`
- `urgent`

---

# 11. FastAPI Backend

Build a modular FastAPI application.

Suggested structure:

backend/
- app/
  - main.py
  - config.py
  - dependencies.py
  - auth/
  - api/
    - routes/
      - auth.py
      - patients.py
      - doctors.py
      - appointments.py
      - schedules.py
      - conversations.py
      - handoffs.py
      - documents.py
      - dashboard.py
      - notifications.py
      - analytics.py
  - services/
    - patient_service.py
    - appointment_service.py
    - scheduling_service.py
    - doctor_service.py
    - handoff_service.py
    - notification_service.py
  - agents/
    - state.py
    - router.py
    - graph.py
    - prompts.py
    - tools.py
    - receptionist.py
    - scheduler.py
    - human_handoff.py
    - doctor_availability.py
  - rag/
    - parse.py
    - chunk.py
    - ingest.py
    - retrieve.py
    - rewrite.py
    - rerank.py
    - pipeline.py
  - llm/
    - key_pool.py
    - chat.py
    - embeddings.py
  - repositories/
  - integrations/
    - google_calendar.py
  - schemas/
  - utils/
- tests/
- requirements.txt
- .env.example
- README.md

Use:

- Pydantic request and response schemas.
- Dependency injection.
- Authentication middleware/dependencies.
- Role-based authorisation.
- Structured logging.
- Clear error handling.
- API versioning, such as `/api/v1`.

---

# 12. Next.js Frontend

Suggested structure:

frontend/
- app/
  - (public)/
    - page.tsx
    - about/
    - doctors/
    - services/
    - faq/
    - contact/
  - (auth)/
    - login/
    - register/
    - verify/
  - patient/
    - dashboard/
    - chat/
    - appointments/
    - profile/
    - notifications/
  - staff/
    - dashboard/
    - appointments/
    - doctors/
    - schedules/
    - patients/
    - conversations/
    - handoffs/
    - knowledge-base/
    - analytics/
    - settings/
  - api/
  - layout.tsx
- components/
  - ui/
  - public/
  - patient/
  - staff/
  - chat/
  - shared/
- hooks/
- lib/
- services/
- types/

Use shadcn/ui for consistent components.

Use Tailwind CSS for styling.

Use Framer Motion / Motion for restrained, purposeful animations.

### Frontend design requirements

The entire product must feel like a polished, modern healthcare SaaS platform.

Public website:
- Premium visual identity.
- Clear typography.
- Strong visual hierarchy.
- Beautiful doctor and service cards.
- Smooth transitions.
- Responsive layouts.
- Professional healthcare aesthetic.

Patient portal:
- Simple and welcoming.
- Easy appointment navigation.
- Clean chat experience.
- Clear booking status.
- Mobile-first usability.

Staff dashboard:
- Professional SaaS dashboard design.
- Sidebar navigation.
- Top navigation bar.
- Statistics cards.
- Data tables.
- Search and filters.
- Charts.
- Drawers and dialogs.
- Calendar and schedule interfaces.
- Clear loading, empty and error states.

Avoid generic template-like interfaces.

Use consistent spacing, typography, colour tokens, border radii and interaction patterns.

Animations must never interfere with usability or accessibility.

---

# 13. Authentication and Permissions

Use Supabase Auth.

### Patient roles

Patients can:

- Access their own dashboard.
- Chat with the AI receptionist.
- Manage their appointments.
- View their own notifications.
- Update permitted profile information.

### Staff roles

Support at least:

- Clinic Administrator.
- Receptionist.
- Doctor / Schedule Manager.

Permissions must be configurable and enforced on the backend.

Examples:

- Receptionists can manage appointments and respond to handoffs.
- Schedule managers can manage doctor schedules.
- Administrators can manage staff, clinic configuration and knowledge documents.

Only authorised staff can access administrative agents and tools.

Never trust a role or user ID supplied by the frontend without verifying it against the authenticated session.

---

# 14. LLM Layer and Reliability

Support configurable providers:

- Groq.
- Gemini.
- OpenRouter.

Implement:

- Multiple API keys per provider.
- Round-robin key selection.
- Rate-limit cooldowns.
- Provider fallbacks.
- Request timeouts.
- Retry handling.
- Structured output validation.
- Tool-calling compatibility checks.

The application must degrade gracefully when a provider becomes unavailable.

Do not log full API keys, phone numbers or sensitive conversation contents.

Use low-cost, fast models for routing and query rewriting where appropriate.

Use more capable models for agent reasoning and tool selection.

All model names and tool-calling compatibility must be verified before implementation.

---

# 15. API and Background Operations

FastAPI must expose endpoints for:

- Authentication and profile access.
- Public clinic information.
- Doctors and services.
- Patient management.
- Appointment operations.
- Doctor schedules.
- AI chat.
- Conversation history.
- Handoff management.
- Knowledge base operations.
- Notifications.
- Dashboard statistics.
- Analytics.

Background operations should handle:

- PDF indexing.
- Calendar synchronisation retries.
- Notifications.
- Scheduled administrative tasks.

Use a reliable background task mechanism suitable for the deployment environment.

Do not rely on an in-memory background task for critical operations that must survive process restarts.

---

# 16. Security and Privacy

- Keep all service-role credentials server-side.
- Never expose LLM API keys to the browser.
- Enable RLS on database tables.
- Verify patient ownership for appointments.
- Enforce staff role permissions.
- Validate every API request.
- Validate all agent tool arguments.
- Prevent prompt injection from uploaded documents.
- Rate-limit authentication and sensitive endpoints.
- Protect against patient-data enumeration.
- Mask phone numbers in logs.
- Avoid storing unnecessary sensitive data.
- Record important administrative actions.
- Secure document uploads.
- Restrict access to clinic documents.
- Define data retention and deletion policies.

For real patient data, use AI providers and service tiers with appropriate privacy and data-processing terms. Do not assume free-tier providers are suitable for production patient information.

---

# 17. Error Handling and Monitoring

Use structured application logging and correlation IDs.

Handle:

- LLM rate limits.
- Provider failures.
- Embedding failures.
- Database outages.
- Invalid patient information.
- Invalid appointment slots.
- Double-booking conflicts.
- Calendar failures.
- Failed PDF ingestion.
- Agent routing failures.
- Failed handoff creation.
- Failed notification delivery.

Never show internal stack traces to patients.

Google Calendar failure must not invalidate a successfully committed Supabase appointment.

A failed handoff or notification must be visible to staff and recoverable.

---

# 18. Testing and Acceptance Criteria

## RAG tests

- PDF ingestion works.
- Re-ingestion is idempotent.
- Hybrid retrieval finds relevant content.
- Query rewriting handles follow-up questions.
- Reranking improves retrieval quality.
- Unanswerable questions return no relevant information.
- Prompt injection inside documents does not alter system behaviour.

## Scheduling tests

- Working hours generate correct slots.
- Lunch breaks are respected.
- Time off is respected.
- Past slots are excluded.
- Booking lead time is enforced.
- Double booking is prevented.
- Wrong-phone cancellation fails.
- Correct-phone cancellation succeeds.
- Rescheduling does not lose the original booking if the new booking fails.

## Agent tests

- Receptionist answers from RAG only.
- Scheduler uses real database availability.
- Router preserves active booking context.
- Human Handoff Agent creates escalation records.
- Human Handoff Agent preserves conversation context.
- Unauthorised users cannot invoke staff-only operations.
- Doctor Availability Agent retrieves accurate schedules.
- Doctor Availability Agent detects affected appointments before schedule changes.
- Schedule updates require appropriate permissions and confirmation.

## Frontend and API tests

- Public pages load correctly.
- Patient authentication works.
- Patients cannot access another patient's records.
- Staff permissions work correctly.
- Appointment operations work through the UI and API.
- Handoff conversations are visible to authorised staff.
- Responsive layouts work on mobile and desktop.

## End-to-end acceptance scenarios

1. A visitor opens the landing page and explores clinic services.
2. A visitor views doctors and their verified availability.
3. A patient registers and signs in.
4. A patient asks about opening hours and receives an answer grounded in clinic documents.
5. A patient books an appointment through AI chat.
6. A patient views the appointment in their dashboard.
7. A patient reschedules or cancels an appointment.
8. Two simultaneous bookings cannot reserve the same doctor slot.
9. A patient asks to speak to a human and a handoff appears in the staff dashboard.
10. Staff respond to the patient through the conversation interface.
11. A staff member asks the Doctor Availability Agent to display a doctor's schedule.
12. An authorised staff member requests a schedule change.
13. The system identifies affected appointments before applying the change.
14. The confirmed schedule update is saved and recorded in the audit log.
15. The AI does not provide medical diagnosis or treatment advice.
16. LLM provider failure is handled gracefully.
17. Google Calendar synchronisation works when enabled.
18. Refreshing the browser preserves patient conversations and dashboard state.

---

# 19. Roadmap for the Full Stack and AI Engineers

The **Full Stack Engineer** builds the website, server features and database used by patients and staff. The **AI Engineer** builds the AI that answers questions and helps with tasks. Both can work at the same time.

## 19.1 How to Work Together

- The Full Stack Engineer owns accounts, clinic records, appointments, staff tools and calendar features.
- The AI Engineer owns document search, AI answers, agents and AI safety.
- AI features remain part of the FastAPI backend. The AI Engineer can build and test them with sample clinic and appointment data.
- Agree on simple examples of the information the app and AI share.
- Use sample data when the other engineer's feature is not ready.
- Test each part on its own. Connect the parts when both are ready.
- Do not block one engineer's milestone on the other engineer's work.
- Milestone numbers are for planning; they do not mean one engineer must wait.

## 19.2 Roadmap at a Glance

| Step | Full Stack Engineer | AI Engineer |
|---|---|---|
| 1. Start | Set up the website, server and database | Set up the AI features |
| 2. Clinic information | Build public pages and clinic data features | Search approved clinic documents |
| 3. Patient accounts | Add sign-in, patient pages and data access | Build the AI receptionist |
| 4. Appointments | Add booking, cancellation and rescheduling | Build the AI appointment helper |
| 5. Patient help | Add chat and document screens | Answer questions using clinic information |
| 6. Staff tools | Add staff pages and clinic management features | Route questions to the right AI helper |
| 7. Human help | Add staff request and reply features | Detect when a person should take over |
| 8. Doctor schedules | Add schedule pages and update features | Build the schedule helper |
| 9. Calendar | Connect clinic appointments to Google Calendar | Improve AI reliability and safety |
| 10. Finish | Test and prepare the website and server | Test and prepare the AI features |

## 19.3 Full Stack Engineer Milestones

### Milestone FS1 — Set Up the Website, Server and Database

**Why it matters:** Creates the base for the clinic app.

**Task 1:** Set up the website pages for visitors, patients and staff.

**What it improves:** Gives each user a clear place to start.

**Task 2:** Set up the server, database, sign-in foundation and shared page parts.

**What it improves:** Lets the app store data and share common page features.

**Done when:** The website and server run separately with sample data.

### Milestone FS2 — Build the Public Clinic Website

**Why it matters:** Helps visitors learn about the clinic.

**Task 1:** Build the home, about, services and FAQ pages.

**What it improves:** Explains clinic services and contact options.

**Task 2:** Add server features for clinic, doctor and service details; show them on the doctors and contact pages.

**What it improves:** Keeps public clinic details in one trusted place.

**Done when:** Public pages work with sample clinic data on phones and computers.

### Milestone FS3 — Add Patient Accounts and Pages

**Why it matters:** Gives patients safe access to their information.

**Task 1:** Add account creation, sign-in and sign-out, with server checks for patient and staff access.

**What it improves:** Protects patient information and staff-only features.

**Task 2:** Add patient profile, home and appointment-history pages and the server features they use.

**What it improves:** Lets patients view their own details and appointments.

**Done when:** Tests confirm that patients can only access their own records.

### Milestone FS4 — Add Appointment Booking

**Why it matters:** Lets patients book and manage visits.

**Task 1:** Add server rules and pages for finding available doctors, dates and times, and booking appointments.

**What it improves:** Makes sure bookings use real available times.

**Task 2:** Add server features and pages to view, cancel and change appointments.

**What it improves:** Lets patients manage bookings and prevents double bookings.

**Done when:** Tests cover booking, cancellation, rescheduling and unavailable times.

### Milestone FS5 — Add Chat and Clinic Document Screens

**Why it matters:** Gives patients a place to ask for help and staff a place to manage documents.

**Task 1:** Build the patient chat screen and connect it to a sample AI reply until the AI service is ready.

**What it improves:** Lets chat work continue without waiting for AI.

**Task 2:** Add staff screens and server features to upload documents and show their processing status.

**What it improves:** Lets staff add clinic information for the AI to use.

**Done when:** Chat and document screens can be tested with sample data.

### Milestone FS6 — Build Staff Clinic Tools

**Why it matters:** Helps staff manage daily clinic work.

**Task 1:** Add staff pages and server features for appointments, doctors, patients and dashboard summaries.

**What it improves:** Gives staff one place to manage clinic records.

**Task 2:** Add staff access checks, search and forms for clinic records.

**What it improves:** Makes staff updates easier while keeping access restricted.

**Done when:** Tests confirm staff can use these features and patients cannot.

### Milestone FS7 — Add Patient Requests for Staff

**Why it matters:** Helps patients get a human reply when needed.

**Task 1:** Add server features and a staff list to create, assign and track patient requests.

**What it improves:** Helps staff see who needs help and who is responding.

**Task 2:** Add conversation replies, request completion and staff alerts.

**What it improves:** Lets staff answer patients and finish requests.

**Done when:** A request can be followed from creation through staff reply and completion.

### Milestone FS8 — Add Doctor Schedule Management

**Why it matters:** Helps staff manage doctor working hours safely.

**Task 1:** Add pages and server features to view working hours, days off and affected appointments.

**What it improves:** Shows when doctors are available and which visits may be affected.

**Task 2:** Add schedule changes that require staff confirmation and save a record of each change.

**What it improves:** Prevents unconfirmed changes and keeps a record.

**Done when:** Tests check permissions, affected appointments and confirmation before saving.

### Milestone FS9 — Connect Google Calendar

**Why it matters:** Keeps clinic appointments in sync with Google Calendar.

**Task 1:** Add a secure server connection and check calendar busy times.

**What it improves:** Helps avoid booking times already marked busy.

**Task 2:** Add, remove and retry calendar event updates; show connection and update status to staff.

**What it improves:** Shows staff when calendar updates need attention.

**Done when:** Tests cover successful updates and failures without needing a real Google account.

### Milestone FS10 — Prepare the App for Release

**Why it matters:** Checks that the app is ready to use.

**Task 1:** Check phone and computer layouts, access rules, errors, speed and privacy.

**What it improves:** Finds common problems before release.

**Task 2:** Run app tests and write down how to start, test and release the app.

**What it improves:** Helps the team release and support the app.

**Done when:** The app builds, its tests pass and it can be released separately from unfinished AI work.

## 19.4 AI Engineer Milestones

### Milestone AI1 — Set Up the AI Features

**Why it matters:** Gives AI work its own place to run and test.

**Task 1:** Set up the AI code, private settings and a simple health check in the FastAPI backend.

**What it improves:** Makes the AI service easier to run and keep safe.

**Task 2:** Add connections to the chosen AI providers and test them with sample requests.

**What it improves:** Confirms the AI can answer without needing the clinic app.

**Done when:** AI features pass tests using sample data.

### Milestone AI2 — Find Answers in Clinic Documents

**Why it matters:** Helps AI answer from approved clinic information.

**Task 1:** Prepare sample PDFs so their content can be searched.

**What it improves:** Makes clinic documents usable by AI.

**Task 2:** Add document search and make AI say when it cannot find an answer.

**What it improves:** Reduces guesses and unsupported answers.

**Done when:** Tests show that AI finds useful document content or safely says it cannot answer.

### Milestone AI3 — Build the AI Receptionist

**Why it matters:** Lets patients ask questions in chat.

**Task 1:** Build an AI helper that answers clinic questions using document search.

**What it improves:** Gives patients answers based on approved clinic information.

**Task 2:** Add a chat service that accepts a message and returns the AI reply.

**What it improves:** Lets the website connect to AI chat through an agreed example format.

**Done when:** Tests check correct answers, missing answers and unsafe medical questions.

### Milestone AI4 — Build the AI Appointment Helper

**Why it matters:** Lets patients ask the AI for appointment help.

**Task 1:** Build an AI helper that asks for the details needed to book, cancel or change a visit.

**What it improves:** Makes appointment requests easier to understand.

**Task 2:** Connect the helper to a sample appointment service until the real app service is ready.

**What it improves:** Lets AI work continue without waiting for booking features.

**Done when:** Tests cover appointment questions using sample available times.

### Milestone AI5 — Choose the Right AI Helper

**Why it matters:** Sends each request to the right AI feature.

**Task 1:** Route clinic questions, appointment requests and staff schedule questions to the correct helper.

**What it improves:** Gives each request the right kind of help.

**Task 2:** Save AI conversation progress so it can continue across messages.

**What it improves:** Keeps context during a conversation.

**Done when:** Tests check routing and follow-up messages using sample conversations.

### Milestone AI6 — Make AI Answers Safer

**Why it matters:** Helps prevent unsafe or made-up answers.

**Task 1:** Add checks for medical advice, missing information and unsafe requests.

**What it improves:** Keeps AI replies within approved limits.

**Task 2:** Test AI replies with common questions and difficult examples.

**What it improves:** Finds weak or unsafe replies before release.

**Done when:** Safety tests pass without needing the website or live clinic data.

### Milestone AI7 — Add AI Human Handoff

**Why it matters:** Sends difficult conversations to a real staff member.

**Task 1:** Detect when a patient asks for a person or the AI cannot help.

**What it improves:** Makes sure patients can reach staff when needed.

**Task 2:** Send the request and conversation summary using an agreed sample format.

**What it improves:** Gives staff the details needed to continue the conversation.

**Done when:** Tests confirm that handoff details are sent without relying on the staff dashboard.

### Milestone AI8 — Build the AI Schedule Helper

**Why it matters:** Helps staff ask questions about doctor schedules.

**Task 1:** Let AI read sample schedules and report working hours, days off and possible conflicts.

**What it improves:** Helps staff understand schedule details quickly.

**Task 2:** Let AI suggest changes but require staff confirmation before any real change.

**What it improves:** Keeps staff in control of schedule changes.

**Done when:** Tests check schedule answers, conflict warnings and confirmation steps.

### Milestone AI9 — Improve AI Reliability

**Why it matters:** Keeps AI useful when a provider or request fails.

**Task 1:** Add time limits, retries and a backup provider for AI requests.

**What it improves:** Reduces failed or delayed replies.

**Task 2:** Record service errors without saving private patient messages or keys.

**What it improves:** Helps find problems while protecting private data.

**Done when:** Tests cover provider failures, retries and safe error records.

### Milestone AI10 — Prepare AI for Release

**Why it matters:** Checks that AI features are ready to use.

**Task 1:** Run tests for document answers, chat, appointment help, handoff and schedules.

**What it improves:** Finds AI problems before release.

**Task 2:** Write down how to run, check and recover the AI service.

**What it improves:** Helps the team operate AI features.

**Done when:** AI tests pass and the AI features are ready to join the app.

---

# 20. Definition of Done

The project is complete when:

- The public website is fully functional.
- The patient portal is fully functional.
- The clinic staff dashboard is fully functional.
- All four AI agents work as specified.
- The router selects the correct agent.
- RAG answers are grounded in approved clinic information.
- Appointment operations are reliable.
- Doctor schedule management is operational.
- Human handoffs are functional.
- Role-based permissions are enforced.
- Supabase is the source of truth.
- Google Calendar works when enabled.
- Security and privacy requirements are implemented.
- Tests and acceptance scenarios pass.
- Setup and deployment instructions are documented.

**Final architectural principle:** AI agents should understand requests, choose appropriate tools and coordinate workflows. Actual business operations, permission checks, scheduling rules, database mutations and safety validations must be implemented in deterministic backend services. The LLM must never be the authority for data correctness or access control.