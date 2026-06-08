-- Workspace invites only. Project invites are created in migration
-- 20240007000000_project_members.sql, after the projects table exists.

create table public.workspace_invites (
  id           uuid        primary key default gen_random_uuid(),
  workspace_id uuid        not null references public.workspaces(id) on delete cascade,
  email        text        not null,
  role         public.workspace_role not null default 'member',
  token        uuid        not null unique default gen_random_uuid(),
  invited_by   uuid        not null references auth.users(id) on delete cascade,
  expires_at   timestamptz not null default now() + interval '7 days',
  accepted_at  timestamptz,
  created_at   timestamptz not null default now()
);

create index workspace_invites_workspace_id_idx on public.workspace_invites(workspace_id);
create index workspace_invites_email_idx        on public.workspace_invites(email);
create index workspace_invites_token_idx        on public.workspace_invites(token);
