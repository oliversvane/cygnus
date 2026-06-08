create type public.relation_type as enum (
  'blocks', 'blocked_by', 'relates_to', 'duplicates', 'duplicated_by'
);

create table public.issue_relations (
  id uuid primary key default gen_random_uuid(),
  source_id uuid not null references public.issues(id) on delete cascade,
  target_id uuid not null references public.issues(id) on delete cascade,
  relation_type public.relation_type not null,
  created_by uuid references auth.users(id) on delete set null,
  created_at timestamptz not null default now(),
  unique (source_id, target_id, relation_type),
  constraint no_self_relation check (source_id != target_id)
);
create index issue_relations_source_id_idx on public.issue_relations(source_id);
create index issue_relations_target_id_idx on public.issue_relations(target_id);
