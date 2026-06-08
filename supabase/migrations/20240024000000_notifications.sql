create table public.notifications (
  id bigint generated always as identity primary key,
  recipient_id uuid not null references auth.users(id) on delete cascade,
  workspace_id uuid references public.workspaces(id) on delete cascade,
  actor_id uuid references auth.users(id) on delete set null,
  notification_type text not null,
  resource_type text not null,
  resource_id uuid,
  title text not null,
  body text,
  read_at timestamptz,
  created_at timestamptz not null default now()
);
create index notifications_recipient_unread_idx
  on public.notifications(recipient_id, created_at desc)
  where read_at is null;
create index notifications_recipient_all_idx
  on public.notifications(recipient_id, created_at desc);

create table public.notification_preferences (
  user_id uuid not null references auth.users(id) on delete cascade,
  workspace_id uuid not null references public.workspaces(id) on delete cascade,
  channel text not null,
  event_type text not null,
  enabled boolean not null default true,
  digest_enabled boolean not null default false,
  updated_at timestamptz not null default now(),
  primary key (user_id, workspace_id, channel, event_type)
);
create trigger handle_updated_at before update on public.notification_preferences
  for each row execute procedure moddatetime(updated_at);
