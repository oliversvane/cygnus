create table public.issue_types (
  id         uuid        primary key default gen_random_uuid(),
  project_id uuid        not null references public.projects(id) on delete cascade,
  name       text        not null,
  icon       text        not null default 'circle',
  color      text        not null default '#6B7280',
  is_subtask boolean     not null default false,
  is_default boolean     not null default false,
  position   int         not null default 0,
  created_at timestamptz not null default now()
);

create index issue_types_project_id_idx on public.issue_types(project_id);

-- Trigger function: seed default issue types when a new project is created.
create or replace function public.seed_default_issue_types()
returns trigger
language plpgsql
as $$
begin
  insert into public.issue_types (project_id, name, icon, color, is_default, is_subtask, position) values
    (NEW.id, 'Epic',    'layers',       '#8B5CF6', false, false, 0),
    (NEW.id, 'Story',   'bookmark',     '#10B981', true,  false, 1),
    (NEW.id, 'Task',    'check-circle', '#3B82F6', false, false, 2),
    (NEW.id, 'Bug',     'bug',          '#EF4444', false, false, 3),
    (NEW.id, 'Subtask', 'git-branch',   '#6B7280', false, true,  4);
  return NEW;
end;
$$;

create trigger seed_issue_types_on_project_create
  after insert on public.projects
  for each row execute procedure public.seed_default_issue_types();
