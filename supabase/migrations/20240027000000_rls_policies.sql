-- =============================================================================
-- ROW LEVEL SECURITY POLICIES
-- =============================================================================
-- The backend connects as postgres superuser (bypasses RLS).
-- The Supabase anon/authenticated roles are used by the frontend SDK for
-- Realtime subscriptions and direct client queries.
-- =============================================================================

-- Helper: returns a user's project role, or NULL if not a direct member.
create or replace function public.get_user_project_role(
  p_project_id uuid,
  p_user_id    uuid
)
returns text
language plpgsql
stable
security definer
set search_path = public
as $$
declare
  v_role text;
begin
  select pm.role::text into v_role
  from public.project_members pm
  where pm.project_id = p_project_id
    and pm.user_id    = p_user_id
  limit 1;
  return v_role;
end;
$$;

-- Convenience: true when user is a project lead, workspace admin, or workspace owner.
create or replace function public.is_project_manager(
  p_project_id   uuid,
  p_workspace_id uuid,
  p_user_id      uuid
)
returns boolean
language plpgsql
stable
security definer
set search_path = public
as $$
begin
  return
    public.get_user_project_role(p_project_id, p_user_id) = 'lead'
    or public.get_user_workspace_role(p_workspace_id, p_user_id) in ('owner', 'admin');
end;
$$;


-- =============================================================================
-- WORKSPACES
-- =============================================================================
alter table public.workspaces enable row level security;

create policy "workspaces_select" on public.workspaces
  for select using (
    public.is_workspace_member(id, auth.uid())
  );

create policy "workspaces_insert" on public.workspaces
  for insert with check (auth.uid() is not null);

create policy "workspaces_update" on public.workspaces
  for update using (
    public.get_user_workspace_role(id, auth.uid()) in ('owner', 'admin')
  );

create policy "workspaces_delete" on public.workspaces
  for delete using (
    public.get_user_workspace_role(id, auth.uid()) = 'owner'
  );


-- =============================================================================
-- WORKSPACE_MEMBERS
-- =============================================================================
alter table public.workspace_members enable row level security;

create policy "workspace_members_select" on public.workspace_members
  for select using (
    public.is_workspace_member(workspace_id, auth.uid())
  );

create policy "workspace_members_insert" on public.workspace_members
  for insert with check (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
  );

create policy "workspace_members_update" on public.workspace_members
  for update using (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
  );

create policy "workspace_members_delete" on public.workspace_members
  for delete using (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
    or user_id = auth.uid()
  );


-- =============================================================================
-- WORKSPACE_INVITES
-- =============================================================================
alter table public.workspace_invites enable row level security;

create policy "workspace_invites_select" on public.workspace_invites
  for select using (
    public.is_workspace_member(workspace_id, auth.uid())
    or email = (select email from auth.users where id = auth.uid())
  );

create policy "workspace_invites_insert" on public.workspace_invites
  for insert with check (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
  );

create policy "workspace_invites_update" on public.workspace_invites
  for update using (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
    or email = (select email from auth.users where id = auth.uid())
  );

create policy "workspace_invites_delete" on public.workspace_invites
  for delete using (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
  );


-- =============================================================================
-- PROJECT_INVITES
-- =============================================================================
alter table public.project_invites enable row level security;

create policy "project_invites_select" on public.project_invites
  for select using (
    public.can_access_project(project_id, auth.uid())
    or email = (select email from auth.users where id = auth.uid())
  );

create policy "project_invites_insert" on public.project_invites
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "project_invites_delete" on public.project_invites
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- PROJECTS
-- =============================================================================
alter table public.projects enable row level security;

create policy "projects_select" on public.projects
  for select using (
    public.can_access_project(id, auth.uid())
  );

create policy "projects_insert" on public.projects
  for insert with check (
    public.is_workspace_member(workspace_id, auth.uid())
  );

create policy "projects_update" on public.projects
  for update using (
    public.is_project_manager(id, workspace_id, auth.uid())
  );

create policy "projects_delete" on public.projects
  for delete using (
    public.is_project_manager(id, workspace_id, auth.uid())
  );


-- =============================================================================
-- PROJECT_MEMBERS
-- =============================================================================
alter table public.project_members enable row level security;

create policy "project_members_select" on public.project_members
  for select using (
    public.is_workspace_member(
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "project_members_insert" on public.project_members
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "project_members_update" on public.project_members
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "project_members_delete" on public.project_members
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
    or user_id = auth.uid()
  );


-- =============================================================================
-- ISSUE_TYPES
-- =============================================================================
alter table public.issue_types enable row level security;

create policy "issue_types_select" on public.issue_types
  for select using (
    public.can_access_project(project_id, auth.uid())
  );

create policy "issue_types_insert" on public.issue_types
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "issue_types_update" on public.issue_types
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "issue_types_delete" on public.issue_types
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- CUSTOM_FIELD_DEFINITIONS
-- =============================================================================
alter table public.custom_field_definitions enable row level security;

create policy "custom_field_definitions_select" on public.custom_field_definitions
  for select using (
    public.can_access_project(project_id, auth.uid())
  );

create policy "custom_field_definitions_insert" on public.custom_field_definitions
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "custom_field_definitions_update" on public.custom_field_definitions
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "custom_field_definitions_delete" on public.custom_field_definitions
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- WORKFLOWS
-- =============================================================================
alter table public.workflows enable row level security;

create policy "workflows_select" on public.workflows
  for select using (
    public.can_access_project(project_id, auth.uid())
  );

create policy "workflows_insert" on public.workflows
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "workflows_update" on public.workflows
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "workflows_delete" on public.workflows
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- STATUSES
-- =============================================================================
alter table public.statuses enable row level security;

create policy "statuses_select" on public.statuses
  for select using (
    exists (
      select 1 from public.workflows w
      where w.id = workflow_id
        and public.can_access_project(w.project_id, auth.uid())
    )
  );

create policy "statuses_insert" on public.statuses
  for insert with check (
    exists (
      select 1 from public.workflows w
      where w.id = workflow_id
        and public.is_project_manager(
              w.project_id,
              (select workspace_id from public.projects where id = w.project_id),
              auth.uid()
            )
    )
  );

create policy "statuses_update" on public.statuses
  for update using (
    exists (
      select 1 from public.workflows w
      where w.id = workflow_id
        and public.is_project_manager(
              w.project_id,
              (select workspace_id from public.projects where id = w.project_id),
              auth.uid()
            )
    )
  );

create policy "statuses_delete" on public.statuses
  for delete using (
    exists (
      select 1 from public.workflows w
      where w.id = workflow_id
        and public.is_project_manager(
              w.project_id,
              (select workspace_id from public.projects where id = w.project_id),
              auth.uid()
            )
    )
  );


-- =============================================================================
-- LABELS  (workspace-scoped; project_id may be null)
-- =============================================================================
alter table public.labels enable row level security;

create policy "labels_select" on public.labels
  for select using (
    public.is_workspace_member(workspace_id, auth.uid())
  );

create policy "labels_insert" on public.labels
  for insert with check (
    public.is_workspace_member(workspace_id, auth.uid())
  );

create policy "labels_update" on public.labels
  for update using (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
    or (
      project_id is not null
      and public.get_user_project_role(project_id, auth.uid()) = 'lead'
    )
  );

create policy "labels_delete" on public.labels
  for delete using (
    public.get_user_workspace_role(workspace_id, auth.uid()) in ('owner', 'admin')
    or (
      project_id is not null
      and public.get_user_project_role(project_id, auth.uid()) = 'lead'
    )
  );


-- =============================================================================
-- ISSUES
-- =============================================================================
alter table public.issues enable row level security;

create policy "issues_select" on public.issues
  for select using (
    public.can_access_project(project_id, auth.uid())
  );

create policy "issues_insert" on public.issues
  for insert with check (
    public.can_access_project(project_id, auth.uid())
    and coalesce(public.get_user_project_role(project_id, auth.uid()), 'member') != 'viewer'
  );

create policy "issues_update" on public.issues
  for update using (
    public.can_access_project(project_id, auth.uid())
    and coalesce(public.get_user_project_role(project_id, auth.uid()), 'member') != 'viewer'
  );

create policy "issues_delete" on public.issues
  for delete using (
    public.can_access_project(project_id, auth.uid())
    and coalesce(public.get_user_project_role(project_id, auth.uid()), 'member') != 'viewer'
  );


-- =============================================================================
-- ISSUE_CUSTOM_FIELD_VALUES
-- =============================================================================
alter table public.issue_custom_field_values enable row level security;

create policy "issue_custom_field_values_select" on public.issue_custom_field_values
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_custom_field_values_insert" on public.issue_custom_field_values
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "issue_custom_field_values_update" on public.issue_custom_field_values
  for update using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "issue_custom_field_values_delete" on public.issue_custom_field_values
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- ISSUE_RELATIONS
-- =============================================================================
alter table public.issue_relations enable row level security;

create policy "issue_relations_select" on public.issue_relations
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = source_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_relations_insert" on public.issue_relations
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = source_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "issue_relations_delete" on public.issue_relations
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = source_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- ISSUE_ASSIGNEES
-- =============================================================================
alter table public.issue_assignees enable row level security;

create policy "issue_assignees_select" on public.issue_assignees
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_assignees_insert" on public.issue_assignees
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "issue_assignees_delete" on public.issue_assignees
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- ISSUE_WATCHERS
-- =============================================================================
alter table public.issue_watchers enable row level security;

create policy "issue_watchers_select" on public.issue_watchers
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_watchers_insert" on public.issue_watchers
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_watchers_delete" on public.issue_watchers
  for delete using (
    user_id = auth.uid()
    or exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.is_project_manager(
              i.project_id, i.workspace_id, auth.uid()
            )
    )
  );


-- =============================================================================
-- ISSUE_LABELS
-- =============================================================================
alter table public.issue_labels enable row level security;

create policy "issue_labels_select" on public.issue_labels
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_labels_insert" on public.issue_labels
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "issue_labels_delete" on public.issue_labels
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- CHECKLISTS
-- =============================================================================
alter table public.checklists enable row level security;

create policy "checklists_select" on public.checklists
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "checklists_insert" on public.checklists
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "checklists_update" on public.checklists
  for update using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "checklists_delete" on public.checklists
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- CHECKLIST_ITEMS
-- =============================================================================
alter table public.checklist_items enable row level security;

create policy "checklist_items_select" on public.checklist_items
  for select using (
    exists (
      select 1
      from public.checklists cl
      join public.issues i on i.id = cl.issue_id
      where cl.id = checklist_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "checklist_items_insert" on public.checklist_items
  for insert with check (
    exists (
      select 1
      from public.checklists cl
      join public.issues i on i.id = cl.issue_id
      where cl.id = checklist_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "checklist_items_update" on public.checklist_items
  for update using (
    exists (
      select 1
      from public.checklists cl
      join public.issues i on i.id = cl.issue_id
      where cl.id = checklist_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "checklist_items_delete" on public.checklist_items
  for delete using (
    exists (
      select 1
      from public.checklists cl
      join public.issues i on i.id = cl.issue_id
      where cl.id = checklist_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- ATTACHMENTS
-- =============================================================================
alter table public.attachments enable row level security;

create policy "attachments_select" on public.attachments
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "attachments_insert" on public.attachments
  for insert with check (
    uploader_id = auth.uid()
    and exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "attachments_delete" on public.attachments
  for delete using (
    uploader_id = auth.uid()
    or exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.is_project_manager(i.project_id, i.workspace_id, auth.uid())
    )
  );


-- =============================================================================
-- COMMENTS
-- =============================================================================
alter table public.comments enable row level security;

create policy "comments_select" on public.comments
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "comments_insert" on public.comments
  for insert with check (
    author_id = auth.uid()
    and exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "comments_update" on public.comments
  for update using (author_id = auth.uid());

create policy "comments_delete" on public.comments
  for delete using (
    author_id = auth.uid()
    or exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.is_project_manager(i.project_id, i.workspace_id, auth.uid())
    )
  );


-- =============================================================================
-- COMMENT_REACTIONS
-- =============================================================================
alter table public.comment_reactions enable row level security;

create policy "comment_reactions_select" on public.comment_reactions
  for select using (
    exists (
      select 1
      from public.comments c
      join public.issues i on i.id = c.issue_id
      where c.id = comment_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "comment_reactions_insert" on public.comment_reactions
  for insert with check (
    user_id = auth.uid()
    and exists (
      select 1
      from public.comments c
      join public.issues i on i.id = c.issue_id
      where c.id = comment_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "comment_reactions_delete" on public.comment_reactions
  for delete using (user_id = auth.uid());


-- =============================================================================
-- COMMENT_MENTIONS
-- =============================================================================
alter table public.comment_mentions enable row level security;

create policy "comment_mentions_select" on public.comment_mentions
  for select using (
    exists (
      select 1
      from public.comments c
      join public.issues i on i.id = c.issue_id
      where c.id = comment_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "comment_mentions_insert" on public.comment_mentions
  for insert with check (
    exists (
      select 1
      from public.comments c
      join public.issues i on i.id = c.issue_id
      where c.id = comment_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );


-- =============================================================================
-- ACTIVITY_LOG  (SELECT only via RLS; writes are by the backend superuser)
-- =============================================================================
alter table public.activity_log enable row level security;

create policy "activity_log_select" on public.activity_log
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );


-- =============================================================================
-- BOARDS
-- =============================================================================
alter table public.boards enable row level security;

create policy "boards_select" on public.boards
  for select using (public.can_access_project(project_id, auth.uid()));

create policy "boards_insert" on public.boards
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "boards_update" on public.boards
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "boards_delete" on public.boards
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- BOARD_COLUMNS
-- =============================================================================
alter table public.board_columns enable row level security;

create policy "board_columns_select" on public.board_columns
  for select using (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.can_access_project(b.project_id, auth.uid())
    )
  );

create policy "board_columns_insert" on public.board_columns
  for insert with check (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.is_project_manager(
              b.project_id,
              (select workspace_id from public.projects where id = b.project_id),
              auth.uid()
            )
    )
  );

create policy "board_columns_update" on public.board_columns
  for update using (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.is_project_manager(
              b.project_id,
              (select workspace_id from public.projects where id = b.project_id),
              auth.uid()
            )
    )
  );

create policy "board_columns_delete" on public.board_columns
  for delete using (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.is_project_manager(
              b.project_id,
              (select workspace_id from public.projects where id = b.project_id),
              auth.uid()
            )
    )
  );


-- =============================================================================
-- BOARD_SWIMLANE_CONFIG
-- =============================================================================
alter table public.board_swimlane_config enable row level security;

create policy "board_swimlane_config_select" on public.board_swimlane_config
  for select using (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.can_access_project(b.project_id, auth.uid())
    )
  );

create policy "board_swimlane_config_insert" on public.board_swimlane_config
  for insert with check (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.is_project_manager(
              b.project_id,
              (select workspace_id from public.projects where id = b.project_id),
              auth.uid()
            )
    )
  );

create policy "board_swimlane_config_update" on public.board_swimlane_config
  for update using (
    exists (
      select 1 from public.boards b
      where b.id = board_id
        and public.is_project_manager(
              b.project_id,
              (select workspace_id from public.projects where id = b.project_id),
              auth.uid()
            )
    )
  );


-- =============================================================================
-- SPRINTS
-- =============================================================================
alter table public.sprints enable row level security;

create policy "sprints_select" on public.sprints
  for select using (public.can_access_project(project_id, auth.uid()));

create policy "sprints_insert" on public.sprints
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "sprints_update" on public.sprints
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "sprints_delete" on public.sprints
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- SPRINT_VELOCITY
-- =============================================================================
alter table public.sprint_velocity enable row level security;

create policy "sprint_velocity_select" on public.sprint_velocity
  for select using (
    exists (
      select 1 from public.sprints s
      where s.id = sprint_id
        and public.can_access_project(s.project_id, auth.uid())
    )
  );


-- =============================================================================
-- SPRINT_ISSUES
-- =============================================================================
alter table public.sprint_issues enable row level security;

create policy "sprint_issues_select" on public.sprint_issues
  for select using (
    exists (
      select 1 from public.sprints s
      where s.id = sprint_id
        and public.can_access_project(s.project_id, auth.uid())
    )
  );

create policy "sprint_issues_insert" on public.sprint_issues
  for insert with check (
    exists (
      select 1 from public.sprints s
      where s.id = sprint_id
        and public.can_access_project(s.project_id, auth.uid())
        and coalesce(public.get_user_project_role(s.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "sprint_issues_update" on public.sprint_issues
  for update using (
    exists (
      select 1 from public.sprints s
      where s.id = sprint_id
        and public.is_project_manager(
              s.project_id,
              (select workspace_id from public.projects where id = s.project_id),
              auth.uid()
            )
    )
  );

create policy "sprint_issues_delete" on public.sprint_issues
  for delete using (
    exists (
      select 1 from public.sprints s
      where s.id = sprint_id
        and public.is_project_manager(
              s.project_id,
              (select workspace_id from public.projects where id = s.project_id),
              auth.uid()
            )
    )
  );


-- =============================================================================
-- RELEASES
-- =============================================================================
alter table public.releases enable row level security;

create policy "releases_select" on public.releases
  for select using (public.can_access_project(project_id, auth.uid()));

create policy "releases_insert" on public.releases
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "releases_update" on public.releases
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "releases_delete" on public.releases
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- ISSUE_RELEASES
-- =============================================================================
alter table public.issue_releases enable row level security;

create policy "issue_releases_select" on public.issue_releases
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "issue_releases_insert" on public.issue_releases
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "issue_releases_delete" on public.issue_releases
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );


-- =============================================================================
-- MILESTONES
-- =============================================================================
alter table public.milestones enable row level security;

create policy "milestones_select" on public.milestones
  for select using (public.can_access_project(project_id, auth.uid()));

create policy "milestones_insert" on public.milestones
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "milestones_update" on public.milestones
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "milestones_delete" on public.milestones
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- EPIC_TIMELINE
-- =============================================================================
alter table public.epic_timeline enable row level security;

create policy "epic_timeline_select" on public.epic_timeline
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "epic_timeline_insert" on public.epic_timeline
  for insert with check (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "epic_timeline_update" on public.epic_timeline
  for update using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "epic_timeline_delete" on public.epic_timeline
  for delete using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.is_project_manager(i.project_id, i.workspace_id, auth.uid())
    )
  );


-- =============================================================================
-- NOTIFICATIONS
-- =============================================================================
alter table public.notifications enable row level security;

create policy "notifications_select" on public.notifications
  for select using (recipient_id = auth.uid());

create policy "notifications_update" on public.notifications
  for update using (recipient_id = auth.uid());


-- =============================================================================
-- NOTIFICATION_PREFERENCES
-- =============================================================================
alter table public.notification_preferences enable row level security;

create policy "notification_preferences_select" on public.notification_preferences
  for select using (user_id = auth.uid());

create policy "notification_preferences_insert" on public.notification_preferences
  for insert with check (user_id = auth.uid());

create policy "notification_preferences_update" on public.notification_preferences
  for update using (user_id = auth.uid());

create policy "notification_preferences_delete" on public.notification_preferences
  for delete using (user_id = auth.uid());


-- =============================================================================
-- SAVED_FILTERS
-- =============================================================================
alter table public.saved_filters enable row level security;

create policy "saved_filters_select" on public.saved_filters
  for select using (
    owner_id = auth.uid()
    or (
      is_shared = true
      and (
        (project_id is null and public.is_workspace_member(workspace_id, auth.uid()))
        or (project_id is not null and public.can_access_project(project_id, auth.uid()))
      )
    )
  );

create policy "saved_filters_insert" on public.saved_filters
  for insert with check (
    owner_id = auth.uid()
    and public.is_workspace_member(workspace_id, auth.uid())
  );

create policy "saved_filters_update" on public.saved_filters
  for update using (owner_id = auth.uid());

create policy "saved_filters_delete" on public.saved_filters
  for delete using (owner_id = auth.uid());


-- =============================================================================
-- AUTOMATION_RULES
-- =============================================================================
alter table public.automation_rules enable row level security;

create policy "automation_rules_select" on public.automation_rules
  for select using (public.can_access_project(project_id, auth.uid()));

create policy "automation_rules_insert" on public.automation_rules
  for insert with check (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "automation_rules_update" on public.automation_rules
  for update using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );

create policy "automation_rules_delete" on public.automation_rules
  for delete using (
    public.is_project_manager(
      project_id,
      (select workspace_id from public.projects where id = project_id),
      auth.uid()
    )
  );


-- =============================================================================
-- AUTOMATION_RUN_LOG  (SELECT only via RLS)
-- =============================================================================
alter table public.automation_run_log enable row level security;

create policy "automation_run_log_select" on public.automation_run_log
  for select using (
    exists (
      select 1 from public.automation_rules ar
      where ar.id = rule_id
        and public.can_access_project(ar.project_id, auth.uid())
    )
  );


-- =============================================================================
-- TIME_LOGS
-- =============================================================================
alter table public.time_logs enable row level security;

create policy "time_logs_select" on public.time_logs
  for select using (
    exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
    )
  );

create policy "time_logs_insert" on public.time_logs
  for insert with check (
    user_id = auth.uid()
    and exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.can_access_project(i.project_id, auth.uid())
        and coalesce(public.get_user_project_role(i.project_id, auth.uid()), 'member') != 'viewer'
    )
  );

create policy "time_logs_update" on public.time_logs
  for update using (user_id = auth.uid());

create policy "time_logs_delete" on public.time_logs
  for delete using (
    user_id = auth.uid()
    or exists (
      select 1 from public.issues i
      where i.id = issue_id
        and public.is_project_manager(i.project_id, i.workspace_id, auth.uid())
    )
  );


-- =============================================================================
-- WORKFLOW_TRANSITIONS  (read-only for members; managed by admins/leads via backend)
-- =============================================================================
alter table public.workflow_transitions enable row level security;

create policy "workflow_transitions_select" on public.workflow_transitions
  for select using (
    exists (
      select 1 from public.workflows w
      where w.id = workflow_id
        and public.can_access_project(w.project_id, auth.uid())
    )
  );
