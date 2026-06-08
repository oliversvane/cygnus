create type public.automation_run_status as enum ('success', 'failure', 'skipped');

create table public.automation_rules (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  name text not null,
  enabled boolean not null default true,
  trigger_type text not null,
  trigger_config jsonb not null default '{}',
  conditions jsonb not null default '[]',
  actions jsonb not null default '[]',
  last_run_at timestamptz,
  run_count bigint not null default 0,
  created_by uuid references auth.users(id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index automation_rules_project_id_idx on public.automation_rules(project_id);
create index automation_rules_trigger_type_idx on public.automation_rules(project_id, trigger_type) where enabled = true;
create trigger handle_updated_at before update on public.automation_rules
  for each row execute procedure moddatetime(updated_at);

create table public.automation_run_log (
  id bigint generated always as identity primary key,
  rule_id uuid not null references public.automation_rules(id) on delete cascade,
  issue_id uuid references public.issues(id) on delete set null,
  status public.automation_run_status not null,
  detail jsonb not null default '{}',
  ran_at timestamptz not null default now()
);
create index automation_run_log_rule_id_idx on public.automation_run_log(rule_id, ran_at desc);

-- Time logging
create table public.time_logs (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references public.issues(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete restrict,
  logged_at date not null default current_date,
  duration_minutes int not null check (duration_minutes > 0),
  description text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index time_logs_issue_id_idx on public.time_logs(issue_id);
create index time_logs_user_id_idx on public.time_logs(user_id);
create trigger handle_updated_at before update on public.time_logs
  for each row execute procedure moddatetime(updated_at);
