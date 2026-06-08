import json
from datetime import datetime, timezone
from uuid import UUID

import asyncpg

from app.exceptions import ConflictError, ForbiddenError, NotFoundError, ValidationError


async def accept_workspace_invite(
    db: asyncpg.Connection,
    token: str,
    user_id: UUID,
    user_email: str,
) -> dict:
    """Find invite by token, validate it, create workspace_member, mark accepted."""
    invite = await db.fetchrow(
        """
        SELECT wi.id, wi.workspace_id, wi.email, wi.role,
               wi.expires_at, wi.accepted_at
        FROM workspace_invites wi
        WHERE wi.token = $1
        """,
        token,
    )
    if not invite:
        raise NotFoundError("Invite")

    if invite["accepted_at"] is not None:
        raise ConflictError("Invite has already been accepted")

    now = datetime.now(timezone.utc)
    if invite["expires_at"] and invite["expires_at"] < now:
        raise ValidationError("Invite has expired")

    # Verify the authenticated user's email matches the invite recipient
    user_row = await db.fetchrow("SELECT email FROM auth.users WHERE id = $1", user_id)
    if user_row["email"].lower() != invite["email"].lower():
        raise ForbiddenError("This invite was sent to a different email address")

    # Check if user is already a member
    existing = await db.fetchrow(
        "SELECT id FROM workspace_members WHERE workspace_id = $1 AND user_id = $2",
        invite["workspace_id"],
        user_id,
    )
    if existing:
        raise ConflictError("Already a member of this workspace")

    async with db.transaction():
        await db.execute(
            """
            INSERT INTO workspace_members (workspace_id, user_id, role)
            VALUES ($1, $2, $3)
            """,
            invite["workspace_id"],
            user_id,
            invite["role"],
        )
        await db.execute(
            "UPDATE workspace_invites SET accepted_at = now() WHERE id = $1",
            invite["id"],
        )

    workspace = await db.fetchrow(
        "SELECT id, slug, name FROM workspaces WHERE id = $1",
        invite["workspace_id"],
    )
    return dict(workspace)


async def get_user_workspaces(
    db: asyncpg.Connection,
    user_id: UUID,
) -> list[dict]:
    """Return list of workspace ids+slugs+names the user belongs to."""
    rows = await db.fetch(
        """
        SELECT w.id, w.slug, w.name, wm.role
        FROM workspaces w
        JOIN workspace_members wm ON wm.workspace_id = w.id
        WHERE wm.user_id = $1
        ORDER BY w.name
        """,
        user_id,
    )
    return [dict(r) for r in rows]


async def update_user_profile(
    db: asyncpg.Connection,
    user_id: UUID,
    display_name: str | None,
    avatar_url: str | None,
) -> dict:
    """Merge display_name and/or avatar_url into auth.users.raw_user_meta_data."""
    patch: dict = {}
    if display_name is not None:
        patch["display_name"] = display_name
    if avatar_url is not None:
        patch["avatar_url"] = avatar_url

    if patch:
        await db.execute(
            """
            UPDATE auth.users
            SET raw_user_meta_data = raw_user_meta_data || $2::jsonb
            WHERE id = $1
            """,
            user_id,
            json.dumps(patch),
        )

    row = await db.fetchrow(
        """
        SELECT id, email,
               raw_user_meta_data->>'display_name' AS display_name,
               raw_user_meta_data->>'avatar_url'   AS avatar_url
        FROM auth.users
        WHERE id = $1
        """,
        user_id,
    )
    if not row:
        raise NotFoundError("User")
    return dict(row)
