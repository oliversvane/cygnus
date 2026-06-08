from uuid import UUID

import asyncpg

from app.exceptions import ConflictError, NotFoundError
from app.workspaces.schemas import WorkspaceCreate, WorkspaceUpdate


async def create_workspace(
    db: asyncpg.Connection,
    data: WorkspaceCreate,
    owner_id: UUID,
) -> dict:
    """Create a new workspace and add the owner as a workspace member."""
    existing = await db.fetchrow(
        "SELECT id FROM workspaces WHERE slug = $1",
        data.slug,
    )
    if existing:
        raise ConflictError(f"Workspace slug '{data.slug}' is already taken")

    async with db.transaction():
        workspace = await db.fetchrow(
            """
            INSERT INTO workspaces (slug, name, owner_id)
            VALUES ($1, $2, $3)
            RETURNING id, slug, name, logo_url, owner_id, settings, created_at
            """,
            data.slug,
            data.name,
            owner_id,
        )
        await db.execute(
            """
            INSERT INTO workspace_members (workspace_id, user_id, role)
            VALUES ($1, $2, 'owner')
            """,
            workspace["id"],
            owner_id,
        )

    return {**dict(workspace), "role": "owner"}


async def get_workspace(
    db: asyncpg.Connection,
    slug: str,
    user_id: UUID,
) -> dict:
    """Fetch a workspace by slug, including the requesting user's role."""
    row = await db.fetchrow(
        """
        SELECT w.id, w.slug, w.name, w.logo_url, w.owner_id, w.settings, w.created_at,
               wm.role
        FROM workspaces w
        JOIN workspace_members wm ON wm.workspace_id = w.id AND wm.user_id = $2
        WHERE w.slug = $1
        """,
        slug,
        user_id,
    )
    if not row:
        raise NotFoundError("Workspace")
    return dict(row)


async def update_workspace(
    db: asyncpg.Connection,
    workspace_id: UUID,
    data: WorkspaceUpdate,
) -> dict:
    """Update mutable workspace fields."""
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.logo_url is not None:
        fields.append(f"logo_url = ${idx}")
        values.append(data.logo_url)
        idx += 1
    if data.settings is not None:
        import json
        fields.append(f"settings = ${idx}::jsonb")
        values.append(json.dumps(data.settings))
        idx += 1

    if not fields:
        # Nothing to update – fetch and return current state
        row = await db.fetchrow(
            "SELECT id, slug, name, logo_url, owner_id, settings, created_at FROM workspaces WHERE id = $1",
            workspace_id,
        )
        return dict(row)

    fields.append("updated_at = now()")
    values.append(workspace_id)
    query = f"""
        UPDATE workspaces
        SET {", ".join(fields)}
        WHERE id = ${idx}
        RETURNING id, slug, name, logo_url, owner_id, created_at
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Workspace")
    return dict(row)


async def list_user_workspaces(
    db: asyncpg.Connection,
    user_id: UUID,
) -> list[dict]:
    """Return all workspaces the user is a member of."""
    rows = await db.fetch(
        """
        SELECT w.id, w.slug, w.name, w.logo_url, w.owner_id, w.settings, w.created_at,
               wm.role
        FROM workspaces w
        JOIN workspace_members wm ON wm.workspace_id = w.id
        WHERE wm.user_id = $1
        ORDER BY w.name
        """,
        user_id,
    )
    return [dict(r) for r in rows]


async def delete_workspace(
    db: asyncpg.Connection,
    workspace_id: UUID,
) -> None:
    """Hard-delete a workspace and all its cascade-dependent rows."""
    result = await db.execute(
        "DELETE FROM workspaces WHERE id = $1",
        workspace_id,
    )
    if result == "DELETE 0":
        raise NotFoundError("Workspace")
