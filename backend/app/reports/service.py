from datetime import date, timedelta
from uuid import UUID

import asyncpg


async def get_burndown(
    db: asyncpg.Connection,
    sprint_id: UUID,
) -> list[dict]:
    """
    Build a burndown by querying the sprint's issues and the activity_log
    for 'done' status transitions within the sprint timeframe.
    """
    sprint = await db.fetchrow(
        "SELECT id, start_date, end_date, status FROM sprints WHERE id = $1",
        sprint_id,
    )
    if not sprint or not sprint["start_date"]:
        return []

    start = sprint["start_date"]
    end = sprint["end_date"] or date.today()

    # Total points committed to sprint
    total_points = await db.fetchval(
        """
        SELECT COALESCE(SUM(i.estimate_points), 0)
        FROM sprint_issues si
        JOIN issues i ON i.id = si.issue_id
        WHERE si.sprint_id = $1 AND si.removed_at IS NULL
        """,
        sprint_id,
    )

    # For each day, calculate how many points were completed (status transition to 'done' category)
    completed_by_day: dict[date, float] = {}
    transitions = await db.fetch(
        """
        SELECT DATE(al.created_at) as day, COALESCE(SUM(i.estimate_points), 0) as points
        FROM activity_log al
        JOIN issues i ON i.id = al.issue_id
        JOIN sprint_issues si ON si.issue_id = i.id AND si.sprint_id = $1
        JOIN statuses s ON s.id::text = al.new_value
        WHERE al.event_type = 'field_changed:status_id'
          AND s.category = 'done'
          AND DATE(al.created_at) BETWEEN $2 AND $3
        GROUP BY DATE(al.created_at)
        ORDER BY day
        """,
        sprint_id,
        start,
        end,
    )

    for row in transitions:
        completed_by_day[row["day"]] = float(row["points"])

    # Build day-by-day burndown
    result = []
    remaining = float(total_points)
    cumulative_completed = 0.0
    current = start
    while current <= end:
        done_today = completed_by_day.get(current, 0.0)
        cumulative_completed += done_today
        remaining = max(0.0, float(total_points) - cumulative_completed)
        result.append({
            "date": current,
            "remaining_points": remaining,
            "completed_points": cumulative_completed,
        })
        current += timedelta(days=1)

    return result


async def get_velocity(
    db: asyncpg.Connection,
    project_id: UUID,
    last_n_sprints: int = 10,
) -> list[dict]:
    """Return velocity data for the last N completed sprints."""
    rows = await db.fetch(
        """
        SELECT s.id as sprint_id, s.name as sprint_name,
               COALESCE(sv.committed_points, 0) as committed,
               COALESCE(sv.completed_points, 0) as completed
        FROM sprints s
        LEFT JOIN sprint_velocity sv ON sv.sprint_id = s.id
        WHERE s.project_id = $1 AND s.status = 'completed'
        ORDER BY s.completed_at DESC
        LIMIT $2
        """,
        project_id,
        last_n_sprints,
    )
    # Return in chronological order
    return [dict(r) for r in reversed(rows)]


async def get_cumulative_flow(
    db: asyncpg.Connection,
    project_id: UUID,
    start_date: date,
    end_date: date,
) -> list[dict]:
    """
    Build CFD by querying daily issue counts per status via activity_log.
    We take a snapshot approach: for each day, count issues per status.
    """
    rows = await db.fetch(
        """
        WITH date_series AS (
            SELECT generate_series($2::date, $3::date, '1 day'::interval)::date as day
        ),
        statuses_for_project AS (
            SELECT s.id, s.name
            FROM statuses s
            JOIN workflows w ON w.id = s.workflow_id
            WHERE w.project_id = $1
        ),
        issue_status_at_day AS (
            SELECT
                ds.day,
                sfp.name as status_name,
                COUNT(DISTINCT i.id) as count
            FROM date_series ds
            CROSS JOIN statuses_for_project sfp
            LEFT JOIN issues i ON i.project_id = $1
                AND i.archived_at IS NULL
                AND i.created_at::date <= ds.day
                -- Status at this day: find latest status change <= day
                AND (
                    SELECT new_value FROM activity_log al
                    WHERE al.issue_id = i.id
                      AND al.event_type = 'field_changed:status_id'
                      AND al.created_at::date <= ds.day
                    ORDER BY al.created_at DESC
                    LIMIT 1
                ) = sfp.id::text
            GROUP BY ds.day, sfp.name
        )
        SELECT day, status_name, count
        FROM issue_status_at_day
        ORDER BY day, status_name
        """,
        project_id,
        start_date,
        end_date,
    )
    return [dict(r) for r in rows]


async def get_cycle_time(
    db: asyncpg.Connection,
    project_id: UUID,
    start_date: date,
    end_date: date,
) -> list[dict]:
    """Return issues with started_at, completed_at and calculated cycle time in days."""
    rows = await db.fetch(
        """
        SELECT i.key as issue_key, i.title,
               i.started_at, i.completed_at,
               CASE
                 WHEN i.started_at IS NOT NULL AND i.completed_at IS NOT NULL
                 THEN EXTRACT(EPOCH FROM (i.completed_at - i.started_at)) / 86400.0
                 ELSE NULL
               END as cycle_time_days
        FROM issues i
        WHERE i.project_id = $1
          AND i.archived_at IS NULL
          AND i.completed_at IS NOT NULL
          AND i.completed_at::date BETWEEN $2 AND $3
        ORDER BY i.completed_at
        """,
        project_id,
        start_date,
        end_date,
    )
    return [dict(r) for r in rows]


async def get_workload(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    """Return workload per user: total assigned + in-progress counts."""
    rows = await db.fetch(
        """
        SELECT
            ia.user_id,
            u.email,
            u.raw_user_meta_data->>'display_name' as display_name,
            COUNT(DISTINCT ia.issue_id) as assigned_count,
            COUNT(DISTINCT CASE
                WHEN s.category = 'in_progress' THEN ia.issue_id
                ELSE NULL
            END) as in_progress_count
        FROM issue_assignees ia
        JOIN issues i ON i.id = ia.issue_id
        JOIN auth.users u ON u.id = ia.user_id
        LEFT JOIN statuses s ON s.id = i.status_id
        WHERE i.project_id = $1 AND i.archived_at IS NULL
        GROUP BY ia.user_id, u.email, u.raw_user_meta_data->>'display_name'
        ORDER BY assigned_count DESC
        """,
        project_id,
    )
    return [dict(r) for r in rows]
