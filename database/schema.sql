-- =============================================================================
-- Nanvi Manufacturing AI & Nanvi AI Assistant — Optional Supabase SQL Schema
-- Run once in Supabase SQL Editor when enabling remote Supabase persistence.
-- Local execution uses SQLite automatically and does NOT require Supabase.
-- =============================================================================

create table if not exists folders (
  id text primary key,
  name text not null,
  created_at timestamptz default now(),
  data_source text default 'user'
);

create table if not exists documents (
  id text primary key,
  folder_id text references folders(id) on delete cascade,
  name text not null,
  text text,
  pages jsonb default '[]'::jsonb,
  engineering_records jsonb default '[]'::jsonb,
  document_type text default 'text',
  ingestion_status text default 'ready',
  created_at timestamptz default now(),
  data_source text default 'user'
);

create table if not exists analysis_runs (
  id text primary key,
  folder_id text,
  query text,
  status text,
  answer text,
  created_at timestamptz default now()
);

create table if not exists agent_executions (
  id text primary key,
  run_id text references analysis_runs(id) on delete cascade,
  agent_id text,
  status text,
  output jsonb,
  data_source text,
  created_at timestamptz default now()
);

create table if not exists human_approvals (
  id text primary key,
  run_id text,
  agent_id text,
  decision text,
  approved_by text,
  created_at timestamptz default now()
);

alter table folders enable row level security;
alter table documents enable row level security;
alter table analysis_runs enable row level security;
alter table agent_executions enable row level security;
alter table human_approvals enable row level security;

-- Engineering Knowledge Graph Tables
create table if not exists engineering_entities (
  id uuid primary key default gen_random_uuid(),
  entity_type text not null,
  entity_name text not null,
  normalized_name text not null,
  description text,
  properties jsonb not null default '{}'::jsonb,
  project_id text,
  source_document_id text,
  source_status text not null default 'MOCK',
  verification_status text not null default 'PENDING_APPROVAL',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create unique index if not exists engineering_entities_identity
  on engineering_entities(entity_type, normalized_name, coalesce(project_id, ''));
create index if not exists engineering_entities_type on engineering_entities(entity_type);

create table if not exists engineering_relationships (
  id uuid primary key default gen_random_uuid(),
  source_entity_id uuid not null references engineering_entities(id) on delete cascade,
  relationship_type text not null,
  target_entity_id uuid not null references engineering_entities(id) on delete cascade,
  properties jsonb not null default '{}'::jsonb,
  source_document_id text,
  evidence_id uuid,
  verification_status text not null default 'PENDING_APPROVAL',
  approval_status text not null default 'PENDING',
  created_at timestamptz not null default now(),
  unique(source_entity_id, relationship_type, target_entity_id),
  check (source_entity_id <> target_entity_id)
);
create index if not exists engineering_relationships_source on engineering_relationships(source_entity_id);
create index if not exists engineering_relationships_target on engineering_relationships(target_entity_id);

create table if not exists engineering_evidence (
  id uuid primary key default gen_random_uuid(),
  entity_id uuid references engineering_entities(id) on delete cascade,
  relationship_id uuid references engineering_relationships(id) on delete cascade,
  source_document_id text,
  evidence_text text not null,
  page_number integer,
  source_location text,
  evidence_type text not null default 'EXTRACTED',
  verification_status text not null default 'PENDING_APPROVAL',
  created_at timestamptz not null default now(),
  check ((entity_id is not null and relationship_id is null)
      or (entity_id is null and relationship_id is not null))
);
create index if not exists engineering_evidence_entity on engineering_evidence(entity_id);
create index if not exists engineering_evidence_relationship on engineering_evidence(relationship_id);

create table if not exists engineering_entity_versions (
  id uuid primary key default gen_random_uuid(),
  entity_id uuid not null references engineering_entities(id) on delete cascade,
  version_number integer not null,
  previous_properties jsonb not null default '{}'::jsonb,
  new_properties jsonb not null default '{}'::jsonb,
  change_reason text,
  changed_by text,
  approval_status text not null default 'PENDING',
  created_at timestamptz not null default now(),
  unique(entity_id, version_number)
);

create table if not exists specification_selections (
  id uuid primary key default gen_random_uuid(),
  session_id text not null,
  folder_id text,
  source_document_id text,
  field_name text not null,
  entity_id uuid references engineering_entities(id),
  selected_value jsonb,
  provenance text not null check (provenance in ('USER_PROVIDED', 'USER_CONFIRMED')),
  created_at timestamptz not null default now()
);
create index if not exists specification_selections_session on specification_selections(session_id);

-- Nanvi AI Assistant Project Conversation, Modification & Quotation Version Tables
create table if not exists assistant_conversations (
  id text primary key,
  project_id text not null,
  session_id text,
  role text not null,
  content text not null,
  run_id text,
  metadata jsonb default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists assistant_conversations_project on assistant_conversations(project_id);

create table if not exists project_modifications (
  id text primary key,
  project_id text not null,
  session_id text,
  field_category text not null,
  field_name text not null,
  previous_value jsonb default '{}'::jsonb,
  new_value jsonb default '{}'::jsonb,
  status text not null default 'PENDING',
  requested_query text,
  confirmed_by text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists project_modifications_project on project_modifications(project_id);

create table if not exists quotation_versions (
  id text primary key,
  project_id text not null,
  quote_id text not null,
  version_number integer not null,
  quotation_data jsonb not null default '{}'::jsonb,
  pdf_path text,
  change_summary text,
  created_at timestamptz not null default now()
);
create index if not exists quotation_versions_project on quotation_versions(project_id);

alter table engineering_entities enable row level security;
alter table engineering_relationships enable row level security;
alter table engineering_evidence enable row level security;
alter table engineering_entity_versions enable row level security;
alter table specification_selections enable row level security;
alter table assistant_conversations enable row level security;
alter table project_modifications enable row level security;
alter table quotation_versions enable row level security;
