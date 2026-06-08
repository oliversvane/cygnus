create table public.worklogs (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references public.issues(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  duration_seconds int not null,
  description text,
  logged_at date not null default current_date,
  created_at timestamptz not null default now()
);
create index worklogs_issue_id_idx on public.worklogs(issue_id);
create index worklogs_user_id_idx on public.worklogs(user_id);
