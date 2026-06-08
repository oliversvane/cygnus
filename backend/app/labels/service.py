from uuid import UUID

import asyncpg

from app.exceptions import NotFoundError
from app.labels.schemas import LabelCreate, LabelUpdate


async def list_labels(
    db: asyncpg.Connection,
    workspace_id: UUID,
    project_id: UUID | None = None,
) -> list[dict]:
    """List labels for a workspace, optionally filtered by project."""
    if project_id is not None:
        rows = await db.fetch(
            """
            SELECT id, workspace_id, project_id, name, color, created_at
            FROM labels
            WHERE workspace_id = $1 AND project_id = $2
            ORDER BY name
            """,
            workspace_id,
            project_id,
        )
    else:
        rows = await db.fetch(
            """
            SELECT id, workspace_id, project_id, name, color, created_at
            FROM labels
            WHERE workspace_id = $1
            ORDER BY name
            """,
            workspace_id,
        )
    return [dict(r) for r in rows]


async def create_label(
    db: asyncpg.Connection,
    workspace_id: UUID,
    data: LabelCreate,
) -> dict:
    """Insert a new label row."""
    row = await db.fetchrow(
        """
        INSERT INTO labels (workspace_id, project_id, name, color)
        VALUES ($1, $2, $3, $4)
        RETURNING id, workspace_id, project_id, name, color, created_at
        """,
        workspace_id,
        data.project_id,
        data.name,
        data.color,
    )
    return dict(row)


async def update_label(
    db: asyncpg.Connection,
    label_id: UUID,
    workspace_id: UUID,
    data: LabelUpdate,
) -> dict:
    """Partially update a label's name and/or color."""
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.color is not None:
        fields.append(f"color = ${idx}")
        values.append(data.color)
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """
            SELECT id, workspace_id, project_id, name, color, created_at
            FROM labels
            WHERE id = $1 AND workspace_id = $2
            """,
            label_id,
            workspace_id,
        )
        if not row:
            raise NotFoundError("Label")
        return dict(row)

    values.extend([label_id, workspace_id])
    query = f"""
        UPDATE labels
        SET {", ".join(fields)}
        WHERE id = ${idx} AND workspace_id = ${idx + 1}
        RETURNING id, workspace_id, project_id, name, color, created_at
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Label")
    return dict(row)


async def delete_label(
    db: asyncpg.Connection,
    label_id: UUID,
    workspace_id: UUID,
) -> None:
    """Delete a label by id, scoped to the workspace."""
    result = await db.execute(
        "DELETE FROM labels WHERE id = $1 AND workspace_id = $2",
        label_id,
        workspace_id,
    )
    if result == "DELETE 0":
        raise NotFoundError("Label")
