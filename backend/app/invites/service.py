import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID

import asyncpg

from app.exceptions import ConflictError, NotFoundError


async def create_workspace_invite(
    db: asyncpg.Connection,
    workspace_id: UUID,
    email: str,
    role: str,
    inviter_id: UUID,
) -> dict:
    """Create a workspace invite token, expires in 7 days."""
    # Check if invite for this email already exists and is pending
    existing = await db.fetchrow(
        """
        SELECT id FROM workspace_invites
        WHERE workspace_id = $1 AND email = $2 AND accepted_at IS NULL
          AND (expires_at IS NULL OR expires_at > now())
        """,
        workspace_id,
        email,
    )
    if existing:
        raise ConflictError(f"A pending invite for {email} already exists")

    # Also check if the user is already a member
    already_member = await db.fetchrow(
        """
        SELECT wm.id FROM workspace_members wm
        JOIN auth.users u ON u.id = wm.user_id
        WHERE wm.workspace_id = $1 AND u.email = $2
        """,
        workspace_id,
        email,
    )
    if already_member:
        raise ConflictError(f"{email} is already a member of this workspace")

    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(days=7)

    row = await db.fetchrow(
        """
        INSERT INTO workspace_invites (workspace_id, email, role, token, invited_by, expires_at)
        VALUES ($1, $2, $3, $4, $5, $6)
        RETURNING id, email, role, token, expires_at, accepted_at, created_at
        """,
        workspace_id,
        email,
        role,
        token,
        inviter_id,
        expires_at,
    )
    return dict(row)


async def list_workspace_invites(
    db: asyncpg.Connection,
    workspace_id: UUID,
) -> list[dict]:
    """List all invites for a workspace, ordered by creation date."""
    rows = await db.fetch(
        """
        SELECT id, email, role, token, expires_at, accepted_at, created_at
        FROM workspace_invites
        WHERE workspace_id = $1
        ORDER BY created_at DESC
        """,
        workspace_id,
    )
    return [dict(r) for r in rows]


async def revoke_invite(
    db: asyncpg.Connection,
    invite_id: UUID,
    workspace_id: UUID,
) -> None:
    """Delete an invite by id, scoped to the workspace."""
    result = await db.execute(
        "DELETE FROM workspace_invites WHERE id = $1 AND workspace_id = $2",
        invite_id,
        workspace_id,
    )
    # asyncpg returns "DELETE N" string
    if result == "DELETE 0":
        raise NotFoundError("Invite")


async def get_invite_preview(
    db: asyncpg.Connection,
    token: str,
) -> dict:
    """Fetch invite details for the accept page (public endpoint)."""
    row = await db.fetchrow(
        """
        SELECT wi.email, wi.role, wi.expires_at, wi.accepted_at,
               w.name as workspace_name, w.slug as workspace_slug,
               u.email as inviter_email
        FROM workspace_invites wi
        JOIN workspaces w ON w.id = wi.workspace_id
        JOIN auth.users u ON u.id = wi.invited_by
        WHERE wi.token = $1
        """,
        token,
    )
    if not row:
        raise NotFoundError("Invite")
    return dict(row)
