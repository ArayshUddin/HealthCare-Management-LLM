-- AI4: agent workflow state per conversation (e.g. a booking in progress).
-- Owner: AI service. Depends on public.conversations (web app).
-- Safe to re-run.

create table if not exists public.ai_conversation_state (
    conversation_id  uuid primary key references public.conversations (id) on delete cascade,
    active_agent     text,
    state            jsonb not null default '{}'::jsonb,
    updated_at       timestamptz not null default now()
);

-- Server-side only: RLS on with no policies, so browser clients get no access.
alter table public.ai_conversation_state enable row level security;
