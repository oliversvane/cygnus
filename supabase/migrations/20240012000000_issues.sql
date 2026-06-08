create type public.issue_priority as enum ('none', 'low', 'medium', 'high', 'urgent');
create type public.issue_severity as enum ('none', 'low', 'medium', 'high', 'critical');
create type public.triage_status  as enum ('needs_triage', 'triaged', 'wont_fix', 'cannot_reproduce');

create table public.issues (
  id              uuid                   primary key default gen_random_uuid(),
  workspace_id    uuid                   not null references public.workspaces(id) on delete cascade,
  project_id      uuid                   not null references public.projects(id)   on delete cascade,
  issue_type_id   uuid                   references public.issue_types(id)         on delete set null,
  -- Self-referential hierarchy
  parent_id       uuid                   references public.issues(id)              on delete set null,
  epic_id         uuid                   references public.issues(id)              on delete set null,
  -- Human-readable key (e.g. "ACME-42")
  project_key     text                   not null,
  seq_num         integer                not null,
  key             text                   generated always as (project_key || '-' || seq_num::text) stored,
  -- Content
  title           text                   not null,
  description     jsonb,
  -- Workflow
  status_id       uuid                   references public.statuses(id)            on delete set null,
  priority        public.issue_priority  not null default 'none',
  -- Bug tracking
  severity        public.issue_severity  not null default 'none',
  environment     text,
  repro_steps     jsonb,
  affected_version text,
  triage_status   public.triage_status,
  -- Estimation & time tracking
  estimate_points numeric,
  estimate_time   interval,
  time_logged     interval               not null default '0',
  -- Dates
  due_date        date,
  started_at      timestamptz,
  completed_at    timestamptz,
  -- Relations
  reporter_id     uuid                   references auth.users(id) on delete set null,
  -- sprint_id FK is added in migration 20240021 after the sprints table is created.
  sprint_id       uuid,
  -- Lexicographic ordering within board columns / backlogs
  rank            text                   not null default '',
  -- Soft delete / archive
  archived_at     timestamptz,
  created_at      timestamptz            not null default now(),
  updated_at      timestamptz            not null default now(),
  unique (project_id, seq_num)
);

-- Core lookup indexes
create index issues_project_id_idx   on public.issues(project_id);
create index issues_workspace_id_idx on public.issues(workspace_id);
create index issues_status_id_idx    on public.issues(status_id);
create index issues_reporter_id_idx  on public.issues(reporter_id);

-- Partial indexes for optional FK columns
create index issues_sprint_id_idx  on public.issues(sprint_id)  where sprint_id  is not null;
create index issues_epic_id_idx    on public.issues(epic_id)    where epic_id    is not null;
create index issues_parent_id_idx  on public.issues(parent_id)  where parent_id  is not null;

-- Ordering / search
create index issues_rank_idx       on public.issues(project_id, rank);
create index issues_key_idx        on public.issues(key);
create index issues_title_trgm_idx on public.issues using gin (title gin_trgm_ops);

-- updated_at maintenance
create trigger handle_updated_at
  before update on public.issues
  for each row execute procedure moddatetime(updated_at);

-- Auto-increment seq_num per project and copy project key --
create or replace function public.set_issue_seq_num()
returns trigger
language plpgsql
as $$
begin
  -- Grab the next sequence number for this project
  select coalesce(max(seq_num), 0) + 1
    into NEW.seq_num
    from public.issues
   where project_id = NEW.project_id;

  -- Cache the project key so the generated column works correctly
  select key
    into NEW.project_key
    from public.projects
   where id = NEW.project_id;

  return NEW;
end;
$$;

create trigger set_issue_seq_before_insert
  before insert on public.issues
  for each row execute procedure public.set_issue_seq_num();
