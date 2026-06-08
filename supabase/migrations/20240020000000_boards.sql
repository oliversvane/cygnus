create type public.board_type as enum ('kanban', 'scrum');
create type public.swimlane_group as enum ('none', 'assignee', 'epic', 'priority', 'label');

create table public.boards (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  name text not null,
  board_type public.board_type not null default 'kanban',
  is_default boolean not null default false,
  config jsonb not null default '{}',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index boards_project_id_idx on public.boards(project_id);
create trigger handle_updated_at before update on public.boards
  for each row execute procedure moddatetime(updated_at);

create table public.board_columns (
  id uuid primary key default gen_random_uuid(),
  board_id uuid not null references public.boards(id) on delete cascade,
  status_id uuid references public.statuses(id) on delete set null,
  name text not null,
  color text,
  wip_limit int,
  position int not null default 0,
  created_at timestamptz not null default now()
);
create index board_columns_board_id_idx on public.board_columns(board_id);

create table public.board_swimlane_config (
  id uuid primary key default gen_random_uuid(),
  board_id uuid not null unique references public.boards(id) on delete cascade,
  swimlane_by public.swimlane_group not null default 'none',
  config jsonb not null default '{}',
  created_at timestamptz not null default now()
);

-- Trigger to create a default board when project is created
create or replace function public.seed_default_board()
returns trigger language plpgsql as $$
declare
  v_board_id uuid;
  v_statuses record;
begin
  insert into public.boards (project_id, name, board_type, is_default)
  values (NEW.id, 'Board', 'kanban', true)
  returning id into v_board_id;

  -- Create board columns matching the default workflow statuses
  -- Statuses are created by seed_default_workflow trigger, but that runs in same transaction
  -- We query statuses that just got created
  for v_statuses in (
    select s.id, s.name, s.position
    from public.statuses s
    join public.workflows w on w.id = s.workflow_id
    where w.project_id = NEW.id and w.is_default = true
    order by s.position
  ) loop
    insert into public.board_columns (board_id, status_id, name, position)
    values (v_board_id, v_statuses.id, v_statuses.name, v_statuses.position);
  end loop;

  insert into public.board_swimlane_config (board_id) values (v_board_id);

  return NEW;
end;
$$;
-- NOTE: This trigger fires AFTER seed_default_workflow, so statuses exist
create trigger seed_board_on_project_create
  after insert on public.projects
  for each row execute procedure public.seed_default_board();
