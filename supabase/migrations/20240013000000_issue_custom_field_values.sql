create table public.issue_custom_field_values (
  id            uuid        primary key default gen_random_uuid(),
  issue_id      uuid        not null references public.issues(id)                   on delete cascade,
  field_id      uuid        not null references public.custom_field_definitions(id) on delete cascade,
  -- Typed value columns — only the relevant one is populated per field_type
  value_text    text,
  value_number  numeric,
  value_date    date,
  value_user_id uuid        references auth.users(id) on delete set null,
  -- For select / multi_select / tag / complex types
  value_json    jsonb,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now(),
  unique (issue_id, field_id)
);

create index issue_custom_field_values_issue_id_idx on public.issue_custom_field_values(issue_id);
create index issue_custom_field_values_field_id_idx on public.issue_custom_field_values(field_id);

create trigger handle_updated_at
  before update on public.issue_custom_field_values
  for each row execute procedure moddatetime(updated_at);
