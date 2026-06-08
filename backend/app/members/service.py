from uuid import UUID

import asyncpg

from app.exceptions import ForbiddenError, NotFoundError


async def list_workspace_members(
    db: asyncpg.Connection,
    workspace_id: UUID,
) -> list[dict]:
    """List all members of a workspace, joined with auth.users for profile data."""
    rows = await db.fetch(
        """
        SELECT wm.user_id,
               u.email,
               u.raw_user_meta_data->>'display_name' as display_name,
               u.raw_user_meta_data->>'avatar_url' as avatar_url,
               wm.role,
               wm.joined_at
        FROM workspace_members wm
        JOIN auth.users u ON u.id = wm.user_id
        WHERE wm.workspace_id = $1
        ORDER BY wm.joined_at
        """,
        workspace_id,
    )
    return [dict(r) for r in rows]


async def update_member_role(
    db: asyncpg.Connection,
    workspace_id: UUID,
    target_user_id: UUID,
    role: str,
    requester_role: str,
) -> dict:
    """Update a member's role. Only owners can promote to admin; admins can't touch owners."""
    if requester_role not in ("owner", "admin"):
        raise ForbiddenError("Only owners and admins can update member roles")

    target = await db.fetchrow(
        "SELECT role FROM workspace_members WHERE workspace_id = $1 AND user_id = $2",
        workspace_id,
        target_user_id,
    )
    if not target:
        raise NotFoundError("Member")

    # Prevent demotion of owners by non-owners
    if target["role"] == "owner" and requester_role != "owner":
        raise ForbiddenError("Only the workspace owner can change the owner's role")

    if role == "owner" and requester_role != "owner":
        raise ForbiddenError("Only the workspace owner can transfer ownership")

    row = await db.fetchrow(
        """
        UPDATE workspace_members
        SET role = $1
        WHERE workspace_id = $2 AND user_id = $3
        RETURNING user_id, role, joined_at
        """,
        role,
        workspace_id,
        target_user_id,
    )
    if not row:
        raise NotFoundError("Member")

    # Re-join with user info
    user = await db.fetchrow(
        """
        SELECT email,
               raw_user_meta_data->>'display_name' as display_name,
               raw_user_meta_data->>'avatar_url' as avatar_url
        FROM auth.users WHERE id = $1
        """,
        target_user_id,
    )
    return {
        "user_id": row["user_id"],
        "role": row["role"],
        "joined_at": row["joined_at"],
        "email": user["email"] if user else "",
        "display_name": user["display_name"] if user else None,
        "avatar_url": user["avatar_url"] if user else None,
    }


async def remove_member(
    db: asyncpg.Connection,
    workspace_id: UUID,
    target_user_id: UUID,
    requester_role: str,
) -> None:
    """Remove a member from the workspace."""
    if requester_role not in ("owner", "admin"):
        raise ForbiddenError("Only owners and admins can remove members")

    target = await db.fetchrow(
        "SELECT role FROM workspace_members WHERE workspace_id = $1 AND user_id = $2",
        workspace_id,
        target_user_id,
    )
    if not target:
        raise NotFoundError("Member")

    if target["role"] == "owner":
        raise ForbiddenError("Cannot remove the workspace owner")

    if target["role"] == "admin" and requester_role != "owner":
        raise ForbiddenError("Only the workspace owner can remove admins")

    await db.execute(
        "DELETE FROM workspace_members WHERE workspace_id = $1 AND user_id = $2",
        workspace_id,
        target_user_id,
    )
