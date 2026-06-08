create table public.comments (
  id uuid primary key default gen_random_uuid(),
  issue_id uuid not null references public.issues(id) on delete cascade,
  author_id uuid not null references auth.users(id) on delete restrict,
  parent_id uuid references public.comments(id) on delete cascade,
  body jsonb not null,
  edited_at timestamptz,
  deleted_at timestamptz,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index comments_issue_id_idx on public.comments(issue_id);
create index comments_author_id_idx on public.comments(author_id);
create trigger handle_updated_at before update on public.comments
  for each row execute procedure moddatetime(updated_at);

create table public.comment_reactions (
  comment_id uuid not null references public.comments(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  emoji text not null,
  created_at timestamptz not null default now(),
  primary key (comment_id, user_id, emoji)
);

create table public.comment_mentions (
  comment_id uuid not null references public.comments(id) on delete cascade,
  mentioned_user_id uuid not null references auth.users(id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (comment_id, mentioned_user_id)
);

-- Now we can add the FK from attachments to comments
alter table public.attachments
  add constraint attachments_comment_id_fk
  foreign key (comment_id) references public.comments(id) on delete set null;
