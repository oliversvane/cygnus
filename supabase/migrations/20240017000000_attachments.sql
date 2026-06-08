create table public.attachments (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references public.issues(id) on delete cascade,
  comment_id uuid,  -- FK to comments added after comments table exists; nullable
  uploader_id uuid not null references auth.users(id) on delete restrict,
  filename text not null,
  storage_path text not null,
  mime_type text not null,
  size_bytes bigint not null,
  created_at timestamptz not null default now()
);
create index attachments_issue_id_idx on public.attachments(issue_id);
create index attachments_uploader_id_idx on public.attachments(uploader_id);
