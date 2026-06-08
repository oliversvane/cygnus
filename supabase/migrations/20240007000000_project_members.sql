-- Project roles enum
create type public.project_role as enum ('lead', 'member', 'viewer');

-- Project members
create table public.project_members (
  id         uuid                primary key default gen_random_uuid(),
  project_id uuid                not null references public.projects(id) on delete cascade,
  user_id    uuid                not null references auth.users(id) on delete cascade,
  role       public.project_role not null default 'member',
  created_at timestamptz         not null default now(),
  unique (project_id, user_id)
);

create index project_members_user_id_idx    on public.project_members(user_id);
create index project_members_project_id_idx on public.project_members(project_id);

-- Project invites (created here because it references public.projects)
create table public.project_invites (
  id          uuid                not null primary key default gen_random_uuid(),
  project_id  uuid                not null references public.projects(id) on delete cascade,
  email       text                not null,
  role        public.project_role not null default 'member',
  token       uuid                not null unique default gen_random_uuid(),
  invited_by  uuid                not null references auth.users(id) on delete cascade,
  expires_at  timestamptz         not null default now() + interval '7 days',
  accepted_at timestamptz,
  created_at  timestamptz         not null default now()
);

create index project_invites_project_id_idx on public.project_invites(project_id);
create index project_invites_email_idx      on public.project_invites(email);
create index project_invites_token_idx      on public.project_invites(token);
