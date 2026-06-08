-- Partitioned activity log for performance
create table public.activity_log (
  id bigint generated always as identity,
  issue_id uuid not null references public.issues(id) on delete cascade,
  actor_id uuid references auth.users(id) on delete set null,
  event_type text not null,
  old_value jsonb,
  new_value jsonb,
  meta jsonb not null default '{}',
  created_at timestamptz not null default now()
) partition by range (created_at);

-- Create initial partitions (current quarter and next)
create table public.activity_log_2024_q1 partition of public.activity_log
  for values from ('2024-01-01') to ('2024-04-01');
create table public.activity_log_2024_q2 partition of public.activity_log
  for values from ('2024-04-01') to ('2024-07-01');
create table public.activity_log_2024_q3 partition of public.activity_log
  for values from ('2024-07-01') to ('2024-10-01');
create table public.activity_log_2024_q4 partition of public.activity_log
  for values from ('2024-10-01') to ('2025-01-01');
create table public.activity_log_2025_q1 partition of public.activity_log
  for values from ('2025-01-01') to ('2025-04-01');
create table public.activity_log_2025_q2 partition of public.activity_log
  for values from ('2025-04-01') to ('2025-07-01');
create table public.activity_log_2025_q3 partition of public.activity_log
  for values from ('2025-07-01') to ('2025-10-01');
create table public.activity_log_2025_q4 partition of public.activity_log
  for values from ('2025-10-01') to ('2026-01-01');
create table public.activity_log_2026_q1 partition of public.activity_log
  for values from ('2026-01-01') to ('2026-04-01');
create table public.activity_log_2026_q2 partition of public.activity_log
  for values from ('2026-04-01') to ('2026-07-01');

create index activity_log_issue_id_idx on public.activity_log(issue_id, created_at desc);
create index activity_log_actor_id_idx on public.activity_log(actor_id);
create index activity_log_event_type_idx on public.activity_log(event_type);
