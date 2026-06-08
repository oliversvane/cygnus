from uuid import UUID

import asyncpg

from app.exceptions import ConflictError, NotFoundError, ValidationError
from app.sprints.schemas import SprintCreate, SprintUpdate


async def list_sprints(
    db: asyncpg.Connection,
    project_id: UUID,
    status_filter: str | None = None,
) -> list[dict]:
    """Return sprints for a project, optionally filtered by status."""
    if status_filter:
        rows = await db.fetch(
            """
            SELECT s.id, s.project_id, s.board_id, s.name, s.goal, s.status,
                   s.start_date, s.end_date, s.completed_at,
                   sv.committed_points, sv.completed_points
            FROM sprints s
            LEFT JOIN sprint_velocity sv ON sv.sprint_id = s.id
            WHERE s.project_id = $1 AND s.status = $2
            ORDER BY s.start_date NULLS LAST, s.created_at
            """,
            project_id,
            status_filter,
        )
    else:
        rows = await db.fetch(
            """
            SELECT s.id, s.project_id, s.board_id, s.name, s.goal, s.status,
                   s.start_date, s.end_date, s.completed_at,
                   sv.committed_points, sv.completed_points
            FROM sprints s
            LEFT JOIN sprint_velocity sv ON sv.sprint_id = s.id
            WHERE s.project_id = $1
            ORDER BY s.start_date NULLS LAST, s.created_at
            """,
            project_id,
        )

    result = []
    for row in rows:
        sprint = dict(row)
        committed = sprint.pop("committed_points", None)
        completed = sprint.pop("completed_points", None)
        sprint["velocity"] = (
            {"committed_points": committed, "completed_points": completed}
            if committed is not None
            else None
        )
        result.append(sprint)
    return result


async def create_sprint(
    db: asyncpg.Connection,
    project_id: UUID,
    data: SprintCreate,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO sprints (project_id, board_id, name, goal, status, start_date, end_date)
        VALUES ($1, $2, $3, $4, 'planning', $5, $6)
        RETURNING id, project_id, board_id, name, goal, status, start_date, end_date, completed_at
        """,
        project_id,
        data.board_id,
        data.name,
        data.goal,
        data.start_date,
        data.end_date,
    )
    result = dict(row)
    result["velocity"] = None
    return result


async def update_sprint(
    db: asyncpg.Connection,
    sprint_id: UUID,
    project_id: UUID,
    data: SprintUpdate,
) -> dict:
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.goal is not None:
        fields.append(f"goal = ${idx}")
        values.append(data.goal)
        idx += 1
    if data.start_date is not None:
        fields.append(f"start_date = ${idx}")
        values.append(data.start_date)
        idx += 1
    if data.end_date is not None:
        fields.append(f"end_date = ${idx}")
        values.append(data.end_date)
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """SELECT id, project_id, board_id, name, goal, status,
                      start_date, end_date, completed_at
               FROM sprints WHERE id = $1 AND project_id = $2""",
            sprint_id,
            project_id,
        )
        result = dict(row)
        result["velocity"] = None
        return result

    values.extend([sprint_id, project_id])
    query = f"""
        UPDATE sprints SET {", ".join(fields)}
        WHERE id = ${idx} AND project_id = ${idx + 1}
        RETURNING id, project_id, board_id, name, goal, status, start_date, end_date, completed_at
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Sprint")

    result = dict(row)
    result["velocity"] = None
    return result


async def start_sprint(
    db: asyncpg.Connection,
    sprint_id: UUID,
    project_id: UUID,
) -> dict:
    """Activate a sprint. Only one sprint may be active at a time per project."""
    sprint = await db.fetchrow(
        "SELECT id, status FROM sprints WHERE id = $1 AND project_id = $2",
        sprint_id,
        project_id,
    )
    if not sprint:
        raise NotFoundError("Sprint")
    if sprint["status"] != "planning":
        raise ValidationError("Only a planning sprint can be started")

    active = await db.fetchrow(
        "SELECT id FROM sprints WHERE project_id = $1 AND status = 'active'",
        project_id,
    )
    if active:
        raise ConflictError("Another sprint is already active. Complete it before starting a new one.")

    row = await db.fetchrow(
        """
        UPDATE sprints
        SET status = 'active', start_date = COALESCE(start_date, CURRENT_DATE)
        WHERE id = $1
        RETURNING id, project_id, board_id, name, goal, status, start_date, end_date, completed_at
        """,
        sprint_id,
    )
    result = dict(row)
    result["velocity"] = None
    return result


async def complete_sprint(
    db: asyncpg.Connection,
    sprint_id: UUID,
    project_id: UUID,
) -> dict:
    """Complete an active sprint and compute velocity."""
    sprint = await db.fetchrow(
        "SELECT id, status FROM sprints WHERE id = $1 AND project_id = $2",
        sprint_id,
        project_id,
    )
    if not sprint:
        raise NotFoundError("Sprint")
    if sprint["status"] != "active":
        raise ValidationError("Only an active sprint can be completed")

    # Calculate velocity: sum estimate_points for issues in sprint
    committed = await db.fetchval(
        """
        SELECT COALESCE(SUM(i.estimate_points), 0)
        FROM sprint_issues si
        JOIN issues i ON i.id = si.issue_id
        WHERE si.sprint_id = $1 AND si.removed_at IS NULL
        """,
        sprint_id,
    )

    # Completed = issues whose status is in 'done' category
    completed = await db.fetchval(
        """
        SELECT COALESCE(SUM(i.estimate_points), 0)
        FROM sprint_issues si
        JOIN issues i ON i.id = si.issue_id
        JOIN statuses s ON s.id = i.status_id
        WHERE si.sprint_id = $1 AND si.removed_at IS NULL AND s.category = 'done'
        """,
        sprint_id,
    )

    async with db.transaction():
        row = await db.fetchrow(
            """
            UPDATE sprints
            SET status = 'completed', completed_at = now()
            WHERE id = $1
            RETURNING id, project_id, board_id, name, goal, status, start_date, end_date, completed_at
            """,
            sprint_id,
        )
        await db.execute(
            """
            INSERT INTO sprint_velocity (sprint_id, committed_points, completed_points)
            VALUES ($1, $2, $3)
            ON CONFLICT (sprint_id)
            DO UPDATE SET committed_points = EXCLUDED.committed_points,
                          completed_points = EXCLUDED.completed_points
            """,
            sprint_id,
            committed,
            completed,
        )

        # Move unfinished issues back to the backlog:
        # 1. Mark sprint_issues rows as removed
        # 2. Clear sprint_id on the issues themselves
        await db.execute(
            """
            UPDATE sprint_issues
            SET removed_at = now()
            WHERE sprint_id = $1
              AND removed_at IS NULL
              AND issue_id IN (
                SELECT i.id FROM issues i
                WHERE i.sprint_id = $1
                  AND i.status_id NOT IN (
                    SELECT s.id FROM statuses s WHERE s.category = 'done'
                  )
              )
            """,
            sprint_id,
        )
        await db.execute(
            """
            UPDATE issues
            SET sprint_id = NULL, updated_at = now()
            WHERE sprint_id = $1
              AND status_id NOT IN (
                SELECT s.id FROM statuses s WHERE s.category = 'done'
              )
            """,
            sprint_id,
        )

    result = dict(row)
    result["velocity"] = {
        "committed_points": committed,
        "completed_points": completed,
    }
    return result


async def delete_sprint(
    db: asyncpg.Connection,
    sprint_id: UUID,
    project_id: UUID,
) -> None:
    """Delete a sprint that is still in 'planning' status.

    Clears sprint_id on any issues that were added before the sprint started.
    Raises NotFoundError if not found or already active/completed.
    """
    sprint = await db.fetchrow(
        "SELECT id, status FROM sprints WHERE id = $1 AND project_id = $2",
        sprint_id,
        project_id,
    )
    if not sprint:
        raise NotFoundError("Sprint")
    if sprint["status"] not in ("planning",):
        raise ValidationError("Only a sprint in planning status can be deleted")

    async with db.transaction():
        # Detach issues from the sprint
        await db.execute(
            "UPDATE issues SET sprint_id = NULL, updated_at = now() WHERE sprint_id = $1",
            sprint_id,
        )
        await db.execute("DELETE FROM sprint_issues WHERE sprint_id = $1", sprint_id)
        await db.execute("DELETE FROM sprints WHERE id = $1", sprint_id)


async def add_issues_to_sprint(
    db: asyncpg.Connection,
    sprint_id: UUID,
    issue_keys: list[str],
    project_id: UUID,
) -> list[dict]:
    """Add issues (by key) to a sprint."""
    sprint = await db.fetchrow(
        "SELECT id FROM sprints WHERE id = $1 AND project_id = $2",
        sprint_id,
        project_id,
    )
    if not sprint:
        raise NotFoundError("Sprint")

    added = []
    for key in issue_keys:
        issue = await db.fetchrow(
            "SELECT id FROM issues WHERE key = $1 AND project_id = $2 AND archived_at IS NULL",
            key,
            project_id,
        )
        if not issue:
            continue
        await db.execute(
            """
            INSERT INTO sprint_issues (sprint_id, issue_id)
            VALUES ($1, $2)
            ON CONFLICT (sprint_id, issue_id) DO NOTHING
            """,
            sprint_id,
            issue["id"],
        )
        # Also update the sprint_id on the issue itself
        await db.execute(
            "UPDATE issues SET sprint_id = $1, updated_at = now() WHERE id = $2",
            sprint_id,
            issue["id"],
        )
        added.append({"issue_key": key, "issue_id": issue["id"]})
    return added


async def remove_issue_from_sprint(
    db: asyncpg.Connection,
    sprint_id: UUID,
    issue_key: str,
    project_id: UUID,
) -> None:
    """Mark a sprint_issues row as removed and clear sprint_id on the issue."""
    issue = await db.fetchrow(
        "SELECT id FROM issues WHERE key = $1 AND project_id = $2",
        issue_key,
        project_id,
    )
    if not issue:
        raise NotFoundError("Issue")

    await db.execute(
        """
        UPDATE sprint_issues SET removed_at = now()
        WHERE sprint_id = $1 AND issue_id = $2
        """,
        sprint_id,
        issue["id"],
    )
    await db.execute(
        "UPDATE issues SET sprint_id = NULL, updated_at = now() WHERE id = $1 AND sprint_id = $2",
        issue["id"],
        sprint_id,
    )


async def get_sprint_issues(
    db: asyncpg.Connection,
    sprint_id: UUID,
) -> list[dict]:
    """Return all active (not removed) issues in a sprint."""
    rows = await db.fetch(
        """
        SELECT i.id, i.key, i.title, i.status_id, i.priority, i.estimate_points,
               i.due_date, i.rank, i.created_at, i.updated_at
        FROM sprint_issues si
        JOIN issues i ON i.id = si.issue_id
        WHERE si.sprint_id = $1 AND si.removed_at IS NULL AND i.archived_at IS NULL
        ORDER BY i.rank NULLS LAST, i.created_at
        """,
        sprint_id,
    )
    return [dict(r) for r in rows]
