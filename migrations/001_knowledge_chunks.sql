-- AI2: RAG knowledge chunks
-- Owner: AI service. Depends on public.documents (owned by the web app).
-- Safe to re-run: every statement is idempotent.

-- 1. pgvector (Supabase convention: extensions live in the "extensions" schema)
create extension if not exists vector with schema extensions;

-- 2. Chunk table
create table if not exists public.knowledge_chunks (
    id               uuid primary key default gen_random_uuid(),
    document_id      uuid not null references public.documents (id) on delete cascade,
    chunk_index      integer not null check (chunk_index >= 0),
    heading          text,
    content          text not null check (length(content) > 0),
    page_start       integer,
    page_end         integer,
    token_count      integer,
    content_sha256   text not null,
    embedding        extensions.vector(768) not null,
    embedding_model  text not null,
    -- 'simple' config: no English stemming, so Urdu / Roman Urdu terms are kept intact
    fts              tsvector generated always as (
                         to_tsvector('simple', coalesce(heading, '') || ' ' || content)
                     ) stored,
    metadata         jsonb not null default '{}'::jsonb,
    created_at       timestamptz not null default now(),
    unique (document_id, chunk_index)
);

-- 3. Indexes
create index if not exists knowledge_chunks_document_id_idx
    on public.knowledge_chunks (document_id);

create index if not exists knowledge_chunks_embedding_hnsw_idx
    on public.knowledge_chunks using hnsw (embedding extensions.vector_cosine_ops);

create index if not exists knowledge_chunks_fts_idx
    on public.knowledge_chunks using gin (fts);

-- 4. Lock it down: RLS on, no policies.
--    Browser clients (publishable key) get no access; the AI service connects
--    server-side with the database URL, which bypasses RLS.
alter table public.knowledge_chunks enable row level security;
