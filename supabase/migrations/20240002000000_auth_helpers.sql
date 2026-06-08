-- ============================================================
-- Auth helper functions
-- All functions are SECURITY DEFINER so they can be called
-- from RLS policies without privilege escalation issues.
-- ============================================================

-- Returns true if the given user is an active member of the workspace.
-- Uses plpgsql so table references are resolved at call time, not creation time.
create or replace function public.is_workspace_member(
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
  return exists (
    select 1
    from public.workspace_members wm
    where wm.workspace_id = p_workspace_id
      and wm.user_id      = p_user_id
  );
end;
$$;

-- Returns the workspace role for a given user, or NULL if not a member.
create or replace function public.get_user_workspace_role(
  p_workspace_id uuid,
  p_user_id      uuid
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
  select wm.role::text into v_role
  from public.workspace_members wm
  where wm.workspace_id = p_workspace_id
    and wm.user_id      = p_user_id
  limit 1;
  return v_role;
end;
$$;

-- Returns true if the given user is a direct member of the project.
create or replace function public.is_project_member(
  p_project_id uuid,
  p_user_id    uuid
)
returns boolean
language plpgsql
stable
security definer
set search_path = public
as $$
begin
  return exists (
    select 1
    from public.project_members pm
    where pm.project_id = p_project_id
      and pm.user_id    = p_user_id
  );
end;
$$;

-- Returns true if the user can access the project.
-- Access is granted when:
--   (a) the project is public AND the user is a member of its workspace, OR
--   (b) the user is a direct member of the project (regardless of privacy).
create or replace function public.can_access_project(
  p_project_id uuid,
  p_user_id    uuid
)
returns boolean
language plpgsql
stable
security definer
set search_path = public
as $$
begin
  return exists (
    select 1
    from public.projects p
    where p.id = p_project_id
      and (
        (
          p.privacy = 'public'
          and public.is_workspace_member(p.workspace_id, p_user_id)
        )
        or
        public.is_project_member(p_project_id, p_user_id)
      )
  );
end;
$$;
