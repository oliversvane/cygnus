create table public.issue_assignees (
  issue_id uuid not null references public.issues(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  is_primary boolean not null default false,
  assigned_at timestamptz not null default now(),
  primary key (issue_id, user_id)
);
create index issue_assignees_user_id_idx on public.issue_assignees(user_id);

create table public.issue_watchers (
  issue_id uuid not null references public.issues(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  watched_at timestamptz not null default now(),
  primary key (issue_id, user_id)
);
create index issue_watchers_user_id_idx on public.issue_watchers(user_id);

create table public.issue_labels (
  issue_id uuid not null references public.issues(id) on delete cascade,
  label_id uuid not null references public.labels(id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (issue_id, label_id)
);
create index issue_labels_label_id_idx on public.issue_labels(label_id);
