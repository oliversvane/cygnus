create type public.project_privacy as enum ('public', 'private');

create table public.projects (
  id           uuid                   primary key default gen_random_uuid(),
  workspace_id uuid                   not null references public.workspaces(id) on delete cascade,
  name         text                   not null,
  key          varchar(10)            not null,
  description  text,
  privacy      public.project_privacy not null default 'public',
  avatar_url   text,
  lead_id      uuid                   references auth.users(id) on delete set null,
  settings     jsonb                  not null default '{}',
  archived_at  timestamptz,
  created_at   timestamptz            not null default now(),
  updated_at   timestamptz            not null default now(),
  constraint projects_key_format check (key ~ '^[A-Z0-9]+$'),
  unique (workspace_id, key)
);

create index projects_workspace_id_idx on public.projects(workspace_id);

create trigger handle_updated_at
  before update on public.projects
  for each row execute procedure moddatetime(updated_at);
