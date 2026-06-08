import json
from uuid import UUID

import asyncpg

from app.boards.schemas import (
    BoardColumnCreate,
    BoardColumnUpdate,
    BoardCreate,
)
from app.exceptions import NotFoundError


async def _get_columns(db: asyncpg.Connection, board_id: UUID) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT id, board_id, status_id, name, color, wip_limit, position
        FROM board_columns
        WHERE board_id = $1
        ORDER BY position
        """,
        board_id,
    )
    return [dict(r) for r in rows]


async def list_boards(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    """Return all boards for a project, with their columns."""
    rows = await db.fetch(
        """
        SELECT id, project_id, name, board_type, is_default, config, created_at
        FROM boards
        WHERE project_id = $1
        ORDER BY is_default DESC, name
        """,
        project_id,
    )
    result = []
    for row in rows:
        board = dict(row)
        board["columns"] = await _get_columns(db, board["id"])
        if isinstance(board.get("config"), str):
            try:
                board["config"] = json.loads(board["config"])
            except (json.JSONDecodeError, TypeError):
                board["config"] = {}
        result.append(board)
    return result


async def get_board(
    db: asyncpg.Connection,
    board_id: UUID,
) -> dict:
    """Fetch a single board with columns."""
    row = await db.fetchrow(
        """
        SELECT id, project_id, name, board_type, is_default, config, created_at
        FROM boards
        WHERE id = $1
        """,
        board_id,
    )
    if not row:
        raise NotFoundError("Board")
    board = dict(row)
    board["columns"] = await _get_columns(db, board_id)
    if isinstance(board.get("config"), str):
        try:
            board["config"] = json.loads(board["config"])
        except (json.JSONDecodeError, TypeError):
            board["config"] = {}
    return board


async def get_board_issues(
    db: asyncpg.Connection,
    board_id: UUID,
    filters: dict | None = None,
) -> dict[str, list[dict]]:
    """Return issues grouped by status_id for the board's columns."""
    board = await db.fetchrow(
        "SELECT project_id FROM boards WHERE id = $1",
        board_id,
    )
    if not board:
        raise NotFoundError("Board")

    columns = await _get_columns(db, board_id)
    status_ids = [c["status_id"] for c in columns if c.get("status_id")]

    if not status_ids:
        return {}

    conditions = ["i.project_id = $1", "i.archived_at IS NULL", "i.status_id = ANY($2)"]
    values: list = [board["project_id"], status_ids]
    idx = 3

    if filters:
        if filters.get("assignee_id"):
            conditions.append(
                f"EXISTS (SELECT 1 FROM issue_assignees ia WHERE ia.issue_id = i.id AND ia.user_id = ${idx})"
            )
            values.append(filters["assignee_id"])
            idx += 1
        if filters.get("priority"):
            conditions.append(f"i.priority = ${idx}")
            values.append(filters["priority"])
            idx += 1

    where = " AND ".join(conditions)
    rows = await db.fetch(
        f"""
        SELECT i.id, i.key, i.title, i.priority, i.status_id,
               i.estimate_points, i.due_date, i.rank, i.created_at
        FROM issues i
        WHERE {where}
        ORDER BY i.rank NULLS LAST, i.created_at
        """,
        *values,
    )

    grouped: dict[str, list[dict]] = {str(sid): [] for sid in status_ids}
    for row in rows:
        sid = str(row["status_id"])
        if sid in grouped:
            issue = dict(row)
            # Add primary assignee info
            assignee = await db.fetchrow(
                """
                SELECT ia.user_id, u.email,
                       u.raw_user_meta_data->>'display_name' as display_name,
                       u.raw_user_meta_data->>'avatar_url' as avatar_url
                FROM issue_assignees ia
                JOIN auth.users u ON u.id = ia.user_id
                WHERE ia.issue_id = $1 AND ia.is_primary = true
                LIMIT 1
                """,
                row["id"],
            )
            issue["primary_assignee"] = dict(assignee) if assignee else None
            grouped[sid].append(issue)
    return grouped


async def update_board_column(
    db: asyncpg.Connection,
    column_id: UUID,
    data: BoardColumnUpdate,
) -> dict:
    """Update board column metadata."""
    fields = []
    values: list = []
    idx = 1

    if data.wip_limit is not None:
        fields.append(f"wip_limit = ${idx}")
        values.append(data.wip_limit)
        idx += 1
    if data.position is not None:
        fields.append(f"position = ${idx}")
        values.append(data.position)
        idx += 1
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
            "SELECT id, board_id, status_id, name, color, wip_limit, position FROM board_columns WHERE id = $1",
            column_id,
        )
        return dict(row)

    values.append(column_id)
    query = f"""
        UPDATE board_columns
        SET {", ".join(fields)}
        WHERE id = ${idx}
        RETURNING id, board_id, status_id, name, color, wip_limit, position
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Board column")
    return dict(row)


async def update_swimlane(
    db: asyncpg.Connection,
    board_id: UUID,
    swimlane_by: str | None,
) -> dict:
    """UPSERT board swimlane config into the boards config JSON column."""
    row = await db.fetchrow(
        "SELECT id, config FROM boards WHERE id = $1",
        board_id,
    )
    if not row:
        raise NotFoundError("Board")

    config = {}
    if row["config"]:
        try:
            config = json.loads(row["config"]) if isinstance(row["config"], str) else dict(row["config"])
        except (json.JSONDecodeError, TypeError):
            config = {}

    config["swimlane_by"] = swimlane_by

    await db.execute(
        "UPDATE boards SET config = $1 WHERE id = $2",
        json.dumps(config),
        board_id,
    )
    return {"board_id": board_id, "swimlane_by": swimlane_by}


async def add_column(
    db: asyncpg.Connection,
    board_id: UUID,
    data: BoardColumnCreate,
) -> dict:
    """Add a column to a board, using the status name as fallback column name."""
    # Verify the board exists
    board_row = await db.fetchrow("SELECT id FROM boards WHERE id = $1", board_id)
    if not board_row:
        raise NotFoundError("Board")

    # Resolve column name: use provided name or fall back to the status name
    name = data.name
    if not name:
        status_row = await db.fetchrow(
            "SELECT name FROM statuses WHERE id = $1",
            data.status_id,
        )
        if not status_row:
            raise NotFoundError("Status")
        name = status_row["name"]

    row = await db.fetchrow(
        """
        INSERT INTO board_columns (board_id, status_id, name, color, wip_limit, position)
        VALUES ($1, $2, $3, $4, $5, $6)
        RETURNING id, board_id, status_id, name, color, wip_limit, position
        """,
        board_id,
        data.status_id,
        name,
        data.color,
        data.wip_limit,
        data.position,
    )
    return dict(row)


async def delete_column(
    db: asyncpg.Connection,
    board_id: UUID,
    column_id: UUID,
) -> None:
    """Remove a column from a board, verifying ownership."""
    result = await db.execute(
        "DELETE FROM board_columns WHERE id = $1 AND board_id = $2",
        column_id,
        board_id,
    )
    if result == "DELETE 0":
        raise NotFoundError("Board column")


async def create_board(
    db: asyncpg.Connection,
    project_id: UUID,
    data: BoardCreate,
) -> dict:
    """Create a board and auto-create columns from the project's workflow statuses."""
    async with db.transaction():
        board = await db.fetchrow(
            """
            INSERT INTO boards (project_id, name, board_type, is_default)
            VALUES ($1, $2, $3, false)
            RETURNING id, project_id, name, board_type, is_default, config, created_at
            """,
            project_id,
            data.name,
            data.board_type,
        )

        # Create columns from default workflow statuses
        statuses = await db.fetch(
            """
            SELECT s.id, s.name, s.color, s.position
            FROM statuses s
            JOIN workflows w ON w.id = s.workflow_id
            WHERE w.project_id = $1 AND w.is_default = true
            ORDER BY s.position
            """,
            project_id,
        )

        for i, status in enumerate(statuses):
            await db.execute(
                """
                INSERT INTO board_columns (board_id, status_id, name, color, position)
                VALUES ($1, $2, $3, $4, $5)
                """,
                board["id"],
                status["id"],
                status["name"],
                status["color"],
                i,
            )

    result = dict(board)
    result["columns"] = await _get_columns(db, board["id"])
    result["config"] = {}
    return result
