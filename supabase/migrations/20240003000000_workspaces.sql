create table public.workspaces (
  id         uuid        primary key default gen_random_uuid(),
  slug       text        not null unique,
  name       text        not null,
  logo_url   text,
  owner_id   uuid        not null references auth.users(id) on delete restrict,
  settings   jsonb       not null default '{}',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index workspaces_owner_id_idx on public.workspaces(owner_id);

create trigger handle_updated_at
  before update on public.workspaces
  for each row execute procedure moddatetime(updated_at);
