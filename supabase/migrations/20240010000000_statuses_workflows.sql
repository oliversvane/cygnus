create type public.status_category as enum ('todo', 'in_progress', 'done', 'cancelled');

-- Workflows group a set of statuses for a project
create table public.workflows (
  id         uuid        primary key default gen_random_uuid(),
  project_id uuid        not null references public.projects(id) on delete cascade,
  name       text        not null,
  is_default boolean     not null default false,
  created_at timestamptz not null default now()
);

create index workflows_project_id_idx on public.workflows(project_id);

-- Statuses belong to a workflow
create table public.statuses (
  id          uuid                    primary key default gen_random_uuid(),
  workflow_id uuid                    not null references public.workflows(id) on delete cascade,
  name        text                    not null,
  color       text                    not null default '#6B7280',
  category    public.status_category  not null default 'todo',
  position    int                     not null default 0,
  created_at  timestamptz             not null default now()
);

create index statuses_workflow_id_idx on public.statuses(workflow_id);

-- Allowed transitions between statuses within a workflow.
-- from_status_id = NULL means "any / initial transition".
create table public.workflow_transitions (
  id             uuid        primary key default gen_random_uuid(),
  workflow_id    uuid        not null references public.workflows(id) on delete cascade,
  from_status_id uuid        references public.statuses(id) on delete cascade,
  to_status_id   uuid        not null references public.statuses(id) on delete cascade,
  created_at     timestamptz not null default now()
);

create index workflow_transitions_workflow_id_idx    on public.workflow_transitions(workflow_id);
create index workflow_transitions_from_status_id_idx on public.workflow_transitions(from_status_id) where from_status_id is not null;

-- Trigger function: seed default workflow + statuses when a new project is created.
create or replace function public.seed_default_workflow()
returns trigger
language plpgsql
as $$
declare
  v_workflow_id uuid;
  v_todo_id     uuid;
  v_prog_id     uuid;
  v_done_id     uuid;
  v_cancel_id   uuid;
begin
  -- Create the default workflow
  insert into public.workflows (project_id, name, is_default)
  values (NEW.id, 'Default', true)
  returning id into v_workflow_id;

  -- Create statuses
  insert into public.statuses (workflow_id, name, color, category, position)
  values (v_workflow_id, 'To Do', '#6B7280', 'todo', 0)
  returning id into v_todo_id;

  insert into public.statuses (workflow_id, name, color, category, position)
  values (v_workflow_id, 'In Progress', '#3B82F6', 'in_progress', 1)
  returning id into v_prog_id;

  insert into public.statuses (workflow_id, name, color, category, position)
  values (v_workflow_id, 'Done', '#10B981', 'done', 2)
  returning id into v_done_id;

  insert into public.statuses (workflow_id, name, color, category, position)
  values (v_workflow_id, 'Cancelled', '#EF4444', 'cancelled', 3)
  returning id into v_cancel_id;

  -- Allow meaningful transitions (all bidirectional between active states)
  insert into public.workflow_transitions (workflow_id, from_status_id, to_status_id) values
    -- Forward flow
    (v_workflow_id, v_todo_id,   v_prog_id),
    (v_workflow_id, v_todo_id,   v_done_id),
    (v_workflow_id, v_todo_id,   v_cancel_id),
    (v_workflow_id, v_prog_id,   v_done_id),
    (v_workflow_id, v_prog_id,   v_cancel_id),
    -- Backward / re-open
    (v_workflow_id, v_prog_id,   v_todo_id),
    (v_workflow_id, v_done_id,   v_todo_id),
    (v_workflow_id, v_done_id,   v_prog_id),
    (v_workflow_id, v_cancel_id, v_todo_id),
    (v_workflow_id, v_cancel_id, v_prog_id);

  return NEW;
end;
$$;

create trigger seed_workflow_on_project_create
  after insert on public.projects
  for each row execute procedure public.seed_default_workflow();
