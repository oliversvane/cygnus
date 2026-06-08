create type public.workspace_role as enum ('owner', 'admin', 'member', 'viewer');

create table public.workspace_members (
  id           uuid                   primary key default gen_random_uuid(),
  workspace_id uuid                   not null references public.workspaces(id) on delete cascade,
  user_id      uuid                   not null references auth.users(id) on delete cascade,
  role         public.workspace_role  not null default 'member',
  joined_at    timestamptz            not null default now(),
  updated_at   timestamptz            not null default now(),
  unique (workspace_id, user_id)
);

create index workspace_members_user_id_idx      on public.workspace_members(user_id);
create index workspace_members_workspace_id_idx on public.workspace_members(workspace_id);

create trigger handle_updated_at
  before update on public.workspace_members
  for each row execute procedure moddatetime(updated_at);
