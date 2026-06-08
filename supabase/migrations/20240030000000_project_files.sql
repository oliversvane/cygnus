-- Project file library: folders, files, versions, issue links

create table public.project_file_folders (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  parent_id uuid references public.project_file_folders(id) on delete restrict,
  name text not null,
  created_by uuid references auth.users(id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  constraint unique_folder_name_per_parent unique (project_id, parent_id, name),
  constraint no_self_parent check (parent_id != id)
);
create index project_file_folders_project_idx on public.project_file_folders(project_id);
create index project_file_folders_parent_idx on public.project_file_folders(parent_id);
create trigger handle_updated_at before update on public.project_file_folders
  for each row execute procedure moddatetime(updated_at);

create table public.project_files (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.projects(id) on delete cascade,
  folder_id uuid references public.project_file_folders(id) on delete set null,
  name text not null,
  description text,
  owner_id uuid references auth.users(id) on delete set null,
  current_version_id uuid,  -- FK added after project_file_versions is created
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  constraint unique_file_name_per_folder unique (project_id, folder_id, name)
);
create index project_files_project_idx on public.project_files(project_id);
create index project_files_folder_idx on public.project_files(folder_id);
create index project_files_name_trgm_idx on public.project_files using gin (name gin_trgm_ops);
create trigger handle_updated_at before update on public.project_files
  for each row execute procedure moddatetime(updated_at);

create table public.project_file_versions (
  id uuid primary key default gen_random_uuid(),
  file_id uuid not null references public.project_files(id) on delete cascade,
  version_number int not null,
  storage_path text not null,
  mime_type text not null default 'application/octet-stream',
  size_bytes bigint not null default 0,
  version_note text,
  uploaded_by uuid references auth.users(id) on delete set null,
  created_at timestamptz not null default now(),
  constraint unique_version_per_file unique (file_id, version_number)
);
create index project_file_versions_file_idx on public.project_file_versions(file_id);

-- Now add the FK from project_files.current_version_id
alter table public.project_files
  add constraint project_files_current_version_fk
  foreign key (current_version_id) references public.project_file_versions(id)
  on delete set null;

create table public.project_file_issue_links (
  file_id uuid not null references public.project_files(id) on delete cascade,
  issue_id uuid not null references public.issues(id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (file_id, issue_id)
);
create index project_file_issue_links_issue_idx on public.project_file_issue_links(issue_id);
