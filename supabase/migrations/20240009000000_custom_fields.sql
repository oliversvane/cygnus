create type public.custom_field_type as enum (
  'text',
  'number',
  'select',
  'multi_select',
  'date',
  'user',
  'tag',
  'estimate'
);

create table public.custom_field_definitions (
  id         uuid                     primary key default gen_random_uuid(),
  project_id uuid                     not null references public.projects(id) on delete cascade,
  name       text                     not null,
  field_type public.custom_field_type not null,
  config     jsonb                    not null default '{}',
  position   int                      not null default 0,
  required   boolean                  not null default false,
  created_at timestamptz              not null default now(),
  updated_at timestamptz              not null default now()
);

create index custom_field_definitions_project_id_idx on public.custom_field_definitions(project_id);

create trigger handle_updated_at
  before update on public.custom_field_definitions
  for each row execute procedure moddatetime(updated_at);
