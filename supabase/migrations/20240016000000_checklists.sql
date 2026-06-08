create table public.checklists (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references public.issues(id) on delete cascade,
  title text not null,
  position int not null default 0,
  created_at timestamptz not null default now()
);
create index checklists_issue_id_idx on public.checklists(issue_id);

create table public.checklist_items (
  id uuid primary key default gen_random_uuid(),
  checklist_id uuid not null references public.checklists(id) on delete cascade,
  text text not null,
  checked boolean not null default false,
  assignee_id uuid references auth.users(id) on delete set null,
  due_date date,
  position int not null default 0,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index checklist_items_checklist_id_idx on public.checklist_items(checklist_id);
create trigger handle_updated_at before update on public.checklist_items
  for each row execute procedure moddatetime(updated_at);
