from uuid import UUID

import asyncpg

from app.exceptions import NotFoundError
from app.roadmap.schemas import EpicTimelineUpdate, MilestoneCreate, ReleaseCreate


async def get_roadmap(
    db: asyncpg.Connection,
    project_id: UUID,
) -> dict:
    """Return epics with timeline data, releases, and milestones."""
    # Get epics: issues of type 'epic' or those with epic issue type
    epic_rows = await db.fetch(
        """
        SELECT i.id, i.key, i.title, i.status_id, i.parent_id,
               s.name as status_name,
               et.start_date, et.end_date, et.color, et.row_position
        FROM issues i
        LEFT JOIN statuses s ON s.id = i.status_id
        LEFT JOIN epic_timeline et ON et.issue_id = i.id
        JOIN issue_types it ON it.id = i.issue_type_id
        WHERE i.project_id = $1
          AND i.archived_at IS NULL
          AND LOWER(it.name) = 'epic'
        ORDER BY et.row_position NULLS LAST, i.created_at
        """,
        project_id,
    )

    epics = []
    for row in epic_rows:
        epic = dict(row)
        # Fetch assignees for this epic
        assignees = await db.fetch(
            """
            SELECT ia.user_id, u.email,
                   u.raw_user_meta_data->>'display_name' as display_name,
                   u.raw_user_meta_data->>'avatar_url' as avatar_url
            FROM issue_assignees ia
            JOIN auth.users u ON u.id = ia.user_id
            WHERE ia.issue_id = $1
            """,
            row["id"],
        )
        epic["assignees"] = [dict(a) for a in assignees]
        epic["status"] = epic.pop("status_name", None)
        epics.append(epic)

    releases = await list_releases(db, project_id)
    milestones = await list_milestones(db, project_id)

    return {
        "epics": epics,
        "releases": releases,
        "milestones": milestones,
    }


async def update_epic_timeline(
    db: asyncpg.Connection,
    issue_id: UUID,
    data: EpicTimelineUpdate,
) -> dict:
    """Upsert epic_timeline row for an issue."""
    # Verify issue exists
    issue = await db.fetchrow(
        "SELECT id, key, title FROM issues WHERE id = $1",
        issue_id,
    )
    if not issue:
        raise NotFoundError("Issue")

    row = await db.fetchrow(
        """
        INSERT INTO epic_timeline (issue_id, start_date, end_date, color, row_position)
        VALUES ($1, $2, $3, $4, $5)
        ON CONFLICT (issue_id)
        DO UPDATE SET
            start_date = COALESCE(EXCLUDED.start_date, epic_timeline.start_date),
            end_date = COALESCE(EXCLUDED.end_date, epic_timeline.end_date),
            color = COALESCE(EXCLUDED.color, epic_timeline.color),
            row_position = COALESCE(EXCLUDED.row_position, epic_timeline.row_position)
        RETURNING issue_id, start_date, end_date, color, row_position
        """,
        issue_id,
        data.start_date,
        data.end_date,
        data.color,
        data.row_position,
    )
    return dict(row)


async def list_releases(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT id, project_id, name, description, release_date, status
        FROM releases
        WHERE project_id = $1
        ORDER BY release_date NULLS LAST, name
        """,
        project_id,
    )
    return [dict(r) for r in rows]


async def create_release(
    db: asyncpg.Connection,
    project_id: UUID,
    data: ReleaseCreate,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO releases (project_id, name, description, release_date, status)
        VALUES ($1, $2, $3, $4, $5)
        RETURNING id, project_id, name, description, release_date, status
        """,
        project_id,
        data.name,
        data.description,
        data.release_date,
        data.status,
    )
    return dict(row)


async def list_milestones(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT id, project_id, name, description, due_date
        FROM milestones
        WHERE project_id = $1
        ORDER BY due_date NULLS LAST, name
        """,
        project_id,
    )
    return [dict(r) for r in rows]


async def create_milestone(
    db: asyncpg.Connection,
    project_id: UUID,
    data: MilestoneCreate,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO milestones (project_id, name, description, due_date)
        VALUES ($1, $2, $3, $4)
        RETURNING id, project_id, name, description, due_date
        """,
        project_id,
        data.name,
        data.description,
        data.due_date,
    )
    return dict(row)
