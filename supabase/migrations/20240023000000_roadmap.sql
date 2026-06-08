-- Releases / Versions for release planning
create type public.release_status as enum ('unreleased', 'released', 'archived');

create table public.releases (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  name text not null,
  description text,
  release_date date,
  status public.release_status not null default 'unreleased',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index releases_project_id_idx on public.releases(project_id);
create trigger handle_updated_at before update on public.releases
  for each row execute procedure moddatetime(updated_at);

-- Issue-Release association
create table public.issue_releases (
  issue_id uuid not null references public.issues(id) on delete cascade,
  release_id uuid not null references public.releases(id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (issue_id, release_id)
);

-- Milestones
create table public.milestones (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  name text not null,
  description text,
  due_date date,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index milestones_project_id_idx on public.milestones(project_id);
create trigger handle_updated_at before update on public.milestones
  for each row execute procedure moddatetime(updated_at);

-- Epic timeline overlay (for roadmap view)
create table public.epic_timeline (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null unique references public.issues(id) on delete cascade,
  start_date date,
  end_date date,
  color text,
  row_position int not null default 0,
  updated_at timestamptz not null default now()
);
create trigger handle_updated_at before update on public.epic_timeline
  for each row execute procedure moddatetime(updated_at);
