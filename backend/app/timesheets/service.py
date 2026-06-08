from datetime import date
from uuid import UUID

import asyncpg


async def list_timesheet_entries(
    db: asyncpg.Connection,
    project_id: UUID,
    start_date: date,
    end_date: date,
    user_id: UUID | None = None,
    q: str | None = None,
    page: int = 1,
    page_size: int = 50,
    current_user_id: UUID | None = None,
    is_admin: bool = False,
) -> tuple[list[dict], int]:
    """Return a paginated list of timesheet entries for a project date range."""
    params: list = [project_id, start_date, end_date]

    where_extras = ""
    if user_id is not None:
        params.append(user_id)
        where_extras += f" AND w.user_id = ${len(params)}"
    if q is not None:
        params.append(f"%{q}%")
        n = len(params)
        where_extras += (
            f" AND (i.key ILIKE ${n} OR i.title ILIKE ${n} OR w.description ILIKE ${n})"
        )

    base_where = (
        "WHERE i.project_id = $1"
        " AND w.logged_at >= $2 AND w.logged_at <= $3"
        + where_extras
    )

    count_sql = f"""
        SELECT COUNT(*) AS total
        FROM worklogs w
        JOIN issues i ON i.id = w.issue_id
        WHERE i.project_id = $1
          AND w.logged_at >= $2 AND w.logged_at <= $3
        {where_extras}
    """
    total_row = await db.fetchrow(count_sql, *params)
    total = total_row["total"] if total_row else 0

    offset = (page - 1) * page_size
    params_with_paging = params + [page_size, offset]
    limit_n = len(params_with_paging) - 1
    offset_n = len(params_with_paging)

    rows_sql = f"""
        SELECT w.id, w.issue_id, i.key AS issue_key, i.title AS issue_title,
               w.user_id, u.email AS user_email,
               u.raw_user_meta_data->>'display_name' AS user_display_name,
               w.duration_seconds, w.description, w.logged_at, w.created_at
        FROM worklogs w
        JOIN issues i ON i.id = w.issue_id
        JOIN auth.users u ON u.id = w.user_id
        {base_where}
        ORDER BY w.logged_at DESC, w.created_at DESC
        LIMIT ${limit_n} OFFSET ${offset_n}
    """
    rows = await db.fetch(rows_sql, *params_with_paging)

    items = []
    for row in rows:
        entry = dict(row)
        entry["can_delete"] = is_admin or (
            current_user_id is not None and entry["user_id"] == current_user_id
        )
        items.append(entry)

    return items, total


async def get_timesheet_summary(
    db: asyncpg.Connection,
    project_id: UUID,
    start_date: date,
    end_date: date,
    user_id: UUID | None = None,
    q: str | None = None,
) -> dict:
    """Return aggregate timesheet summary for a project date range."""
    params: list = [project_id, start_date, end_date]

    where_extras = ""
    if user_id is not None:
        params.append(user_id)
        where_extras += f" AND w.user_id = ${len(params)}"
    if q is not None:
        params.append(f"%{q}%")
        n = len(params)
        where_extras += (
            f" AND (i.key ILIKE ${n} OR i.title ILIKE ${n} OR w.description ILIKE ${n})"
        )

    base_join = (
        "FROM worklogs w JOIN issues i ON i.id = w.issue_id"
    )
    base_where = (
        "WHERE i.project_id = $1"
        " AND w.logged_at >= $2 AND w.logged_at <= $3"
        + where_extras
    )

    # 1. Overall totals
    totals_sql = f"""
        SELECT COALESCE(SUM(w.duration_seconds), 0) AS total_seconds,
               COUNT(*) AS entry_count,
               COUNT(DISTINCT w.user_id) AS active_users
        {base_join}
        {base_where}
    """
    totals_row = await db.fetchrow(totals_sql, *params)
    total_seconds = int(totals_row["total_seconds"])
    entry_count = int(totals_row["entry_count"])
    active_users = int(totals_row["active_users"])

    # 2. By user
    by_user_sql = f"""
        SELECT w.user_id, u.email AS user_email,
               u.raw_user_meta_data->>'display_name' AS user_display_name,
               COALESCE(SUM(w.duration_seconds), 0) AS total_seconds,
               COUNT(*) AS entry_count
        {base_join}
        JOIN auth.users u ON u.id = w.user_id
        {base_where}
        GROUP BY w.user_id, u.email, u.raw_user_meta_data->>'display_name'
        ORDER BY total_seconds DESC
    """
    by_user_rows = await db.fetch(by_user_sql, *params)
    by_user = [
        {
            "user_id": r["user_id"],
            "user_email": r["user_email"],
            "user_display_name": r["user_display_name"],
            "total_seconds": int(r["total_seconds"]),
            "entry_count": int(r["entry_count"]),
        }
        for r in by_user_rows
    ]

    # 3. By day
    by_day_sql = f"""
        SELECT w.logged_at AS date,
               COALESCE(SUM(w.duration_seconds), 0) AS total_seconds,
               COUNT(*) AS entry_count
        {base_join}
        {base_where}
        GROUP BY w.logged_at
        ORDER BY w.logged_at
    """
    by_day_rows = await db.fetch(by_day_sql, *params)
    by_day = [
        {
            "date": r["date"],
            "total_seconds": int(r["total_seconds"]),
            "entry_count": int(r["entry_count"]),
        }
        for r in by_day_rows
    ]

    # Average across all calendar days in the selected range, not just active logging days
    range_days = (end_date - start_date).days + 1
    average_seconds_per_day = (
        total_seconds / range_days if range_days > 0 else 0.0
    )

    return {
        "total_seconds": total_seconds,
        "entry_count": entry_count,
        "active_users": active_users,
        "average_seconds_per_day": average_seconds_per_day,
        "by_user": by_user,
        "by_day": by_day,
    }
