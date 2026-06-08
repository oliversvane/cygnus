import json
from uuid import UUID

import asyncpg

from app.exceptions import ForbiddenError, NotFoundError
from app.filters.schemas import SavedFilterCreate, SavedFilterUpdate


def _parse_filter(row: dict) -> dict:
    fd = row.get("filter_definition")
    if isinstance(fd, str):
        try:
            row["filter_definition"] = json.loads(fd)
        except (json.JSONDecodeError, TypeError):
            row["filter_definition"] = {}
    return row


async def list_saved_filters(
    db: asyncpg.Connection,
    workspace_id: UUID,
    project_id: UUID | None,
    user_id: UUID,
) -> list[dict]:
    """Return owned filters + shared filters visible to the user."""
    if project_id:
        rows = await db.fetch(
            """
            SELECT id, workspace_id, project_id, owner_id, name,
                   filter_definition, is_shared, created_at
            FROM saved_filters
            WHERE workspace_id = $1
              AND (project_id = $2 OR project_id IS NULL)
              AND (owner_id = $3 OR is_shared = true)
            ORDER BY name
            """,
            workspace_id,
            project_id,
            user_id,
        )
    else:
        rows = await db.fetch(
            """
            SELECT id, workspace_id, project_id, owner_id, name,
                   filter_definition, is_shared, created_at
            FROM saved_filters
            WHERE workspace_id = $1
              AND (owner_id = $2 OR is_shared = true)
            ORDER BY name
            """,
            workspace_id,
            user_id,
        )
    return [_parse_filter(dict(r)) for r in rows]


async def create_filter(
    db: asyncpg.Connection,
    workspace_id: UUID,
    data: SavedFilterCreate,
    owner_id: UUID,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO saved_filters
            (workspace_id, project_id, owner_id, name, filter_definition, is_shared)
        VALUES ($1, $2, $3, $4, $5, $6)
        RETURNING id, workspace_id, project_id, owner_id, name,
                  filter_definition, is_shared, created_at
        """,
        workspace_id,
        data.project_id,
        owner_id,
        data.name,
        json.dumps(data.filter_definition),
        data.is_shared,
    )
    return _parse_filter(dict(row))


async def update_filter(
    db: asyncpg.Connection,
    filter_id: UUID,
    workspace_id: UUID,
    data: SavedFilterUpdate,
    user_id: UUID,
) -> dict:
    current = await db.fetchrow(
        "SELECT owner_id FROM saved_filters WHERE id = $1 AND workspace_id = $2",
        filter_id,
        workspace_id,
    )
    if not current:
        raise NotFoundError("Filter")
    if current["owner_id"] != user_id:
        raise ForbiddenError("Only the filter owner can update this filter")

    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.filter_definition is not None:
        fields.append(f"filter_definition = ${idx}")
        values.append(json.dumps(data.filter_definition))
        idx += 1
    if data.is_shared is not None:
        fields.append(f"is_shared = ${idx}")
        values.append(data.is_shared)
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """SELECT id, workspace_id, project_id, owner_id, name,
                      filter_definition, is_shared, created_at
               FROM saved_filters WHERE id = $1""",
            filter_id,
        )
        return _parse_filter(dict(row))

    values.append(filter_id)
    query = f"""
        UPDATE saved_filters
        SET {", ".join(fields)}
        WHERE id = ${idx}
        RETURNING id, workspace_id, project_id, owner_id, name,
                  filter_definition, is_shared, created_at
    """
    row = await db.fetchrow(query, *values)
    return _parse_filter(dict(row))


async def delete_filter(
    db: asyncpg.Connection,
    filter_id: UUID,
    workspace_id: UUID,
    user_id: UUID,
) -> None:
    current = await db.fetchrow(
        "SELECT owner_id FROM saved_filters WHERE id = $1 AND workspace_id = $2",
        filter_id,
        workspace_id,
    )
    if not current:
        raise NotFoundError("Filter")
    if current["owner_id"] != user_id:
        raise ForbiddenError("Only the filter owner can delete this filter")
    await db.execute(
        "DELETE FROM saved_filters WHERE id = $1",
        filter_id,
    )
