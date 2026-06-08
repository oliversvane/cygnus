-- Cygnus dev seed data
-- Run automatically by: supabase db reset
-- Or manually: psql $DATABASE_URL -f supabase/seed.sql

-- ============================================================
-- Seed a test workspace
-- ============================================================
-- NOTE: The owner_id references auth.users which is managed by
-- Supabase Auth. In local dev, create a user via the Supabase
-- Studio (http://localhost:54323) or the Auth API first, then
-- replace the UUID below with the real user ID.
--
-- For fully automated seeding (e.g. in CI), you can insert
-- directly into auth.users — example commented out below.

insert into auth.users (
  id, instance_id, aud, role,
  email, encrypted_password, email_confirmed_at,
  raw_app_meta_data, raw_user_meta_data,
  created_at, updated_at, confirmation_token, recovery_token,
  email_change_token_new, email_change
)
values (
  '00000000-0000-0000-0000-000000000001',
  '00000000-0000-0000-0000-000000000000',
  'authenticated',
  'authenticated',
  'dev@cygnus.local',
  crypt('password123', gen_salt('bf')),
  now(),
  '{"provider":"email","providers":["email"]}'::jsonb,
  '{"full_name":"Dev User"}'::jsonb,
  now(),
  now(),
  '', '', '', ''
) on conflict (id) do nothing;

-- Insert the test workspace (idempotent)
insert into public.workspaces (id, slug, name, owner_id, settings)
values (
  '00000000-0000-0000-0000-000000000010',
  'acme',
  'Acme Corp',
  '00000000-0000-0000-0000-000000000001',
  '{"default_priority": "medium", "allow_public_projects": true}'::jsonb
)
on conflict (id) do nothing;

-- Add the owner as a workspace member with the 'owner' role
insert into public.workspace_members (workspace_id, user_id, role)
values (
  '00000000-0000-0000-0000-000000000010',
  '00000000-0000-0000-0000-000000000001',
  'owner'
)
on conflict (workspace_id, user_id) do nothing;

-- ============================================================
-- Issue types note
-- ============================================================
-- Default issue types (Epic, Story, Task, Bug, Subtask) are
-- seeded automatically for every new project via the trigger:
--   public.seed_issue_types_on_project_create
-- (defined in migration 20240008000000_issue_types.sql)
--
-- Similarly, a default workflow + statuses are created for
-- every project via the trigger:
--   public.seed_workflow_on_project_create
-- (defined in migration 20240010000000_statuses_workflows.sql)
--
-- No manual seeding of issue types or statuses is needed here.

-- ============================================================
-- Seed a sample project (triggers will create issue types +
-- default workflow automatically)
-- ============================================================
insert into public.projects (id, workspace_id, name, key, description, privacy, lead_id)
values (
  '00000000-0000-0000-0000-000000000020',
  '00000000-0000-0000-0000-000000000010',
  'Acme Platform',
  'ACME',
  'Main platform project for Acme Corp',
  'public',
  '00000000-0000-0000-0000-000000000001'
)
on conflict (id) do nothing;

-- ============================================================
-- Storage buckets (Supabase Storage)
-- ============================================================
insert into storage.buckets (id, name, public)
values
  ('issue-attachments', 'issue-attachments', false),
  ('project-files', 'project-files', false)
on conflict (id) do nothing;
