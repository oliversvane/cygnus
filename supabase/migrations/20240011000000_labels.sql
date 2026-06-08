create table public.labels (
  id           uuid        primary key default gen_random_uuid(),
  workspace_id uuid        not null references public.workspaces(id) on delete cascade,
  -- project_id is optional: NULL means the label is workspace-wide
  project_id   uuid        references public.projects(id) on delete cascade,
  name         text        not null,
  color        text        not null default '#6B7280',
  created_at   timestamptz not null default now()
);

create index labels_workspace_id_idx on public.labels(workspace_id);
create index labels_project_id_idx   on public.labels(project_id) where project_id is not null;
