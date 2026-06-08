create type public.sprint_status as enum ('planning', 'active', 'completed');

create table public.sprints (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  board_id uuid references public.boards(id) on delete set null,
  name text not null,
  goal text,
  status public.sprint_status not null default 'planning',
  start_date date,
  end_date date,
  completed_at timestamptz,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index sprints_project_id_idx on public.sprints(project_id);
create index sprints_status_idx on public.sprints(project_id, status);
create trigger handle_updated_at before update on public.sprints
  for each row execute procedure moddatetime(updated_at);

create table public.sprint_velocity (
  sprint_id uuid primary key references public.sprints(id) on delete cascade,
  committed_points numeric not null default 0,
  completed_points numeric not null default 0,
  calculated_at timestamptz not null default now()
);

-- Now add the FK from issues to sprints (issues.sprint_id was created without FK)
alter table public.issues
  add constraint issues_sprint_id_fk
  foreign key (sprint_id) references public.sprints(id) on delete set null;
