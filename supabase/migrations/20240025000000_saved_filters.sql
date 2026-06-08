create table public.saved_filters (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.workspaces(id) on delete cascade,
  project_id uuid references public.projects(id) on delete cascade,
  owner_id uuid not null references auth.users(id) on delete cascade,
  name text not null,
  filter_definition jsonb not null default '{}',
  is_shared boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index saved_filters_workspace_id_idx on public.saved_filters(workspace_id);
create index saved_filters_project_id_idx on public.saved_filters(project_id) where project_id is not null;
create index saved_filters_owner_id_idx on public.saved_filters(owner_id);
create trigger handle_updated_at before update on public.saved_filters
  for each row execute procedure moddatetime(updated_at);
