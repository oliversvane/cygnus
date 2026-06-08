create table public.sprint_issues (
  sprint_id uuid not null references public.sprints(id) on delete cascade,
  issue_id uuid not null references public.issues(id) on delete cascade,
  added_at timestamptz not null default now(),
  removed_at timestamptz,
  primary key (sprint_id, issue_id)
);
create index sprint_issues_issue_id_idx on public.sprint_issues(issue_id);

-- Partial unique index: an issue can be in only one active sprint at a time
create unique index sprint_issues_one_active_sprint_per_issue
  on public.sprint_issues(issue_id)
  where removed_at is null;
