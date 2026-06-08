import json
from uuid import UUID

import asyncpg


def _to_jsonb(value: str | dict | None) -> str | None:
    """Encode a Python value as a JSON string for asyncpg jsonb parameters."""
    if value is None:
        return None
    if isinstance(value, str):
        return json.dumps(value)   # becomes a JSON string: "ACME-1"
    return json.dumps(value)       # dict → JSON object


async def log_issue_event(
    db: asyncpg.Connection,
    issue_id: UUID,
    actor_id: UUID,
    event_type: str,
    old_value: str | dict | None = None,
    new_value: str | dict | None = None,
    meta: dict | None = None,
) -> None:
    """Insert a single activity log entry for an issue event."""
    await db.execute(
        """
        INSERT INTO activity_log (issue_id, actor_id, event_type, old_value, new_value, meta)
        VALUES ($1, $2, $3, $4::jsonb, $5::jsonb, $6::jsonb)
        """,
        issue_id,
        actor_id,
        event_type,
        _to_jsonb(old_value),
        _to_jsonb(new_value),
        _to_jsonb(meta) if meta is not None else "{}",
    )


async def get_issue_activity(
    db: asyncpg.Connection,
    issue_id: UUID,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """Fetch activity log entries for an issue, newest first."""
    rows = await db.fetch(
        """
        SELECT al.id, al.issue_id, al.actor_id, al.event_type,
               al.old_value, al.new_value, al.meta, al.created_at,
               u.email as actor_email,
               u.raw_user_meta_data->>'display_name' as actor_display_name
        FROM activity_log al
        JOIN auth.users u ON u.id = al.actor_id
        WHERE al.issue_id = $1
        ORDER BY al.created_at DESC
        LIMIT $2 OFFSET $3
        """,
        issue_id,
        limit,
        offset,
    )
    return [dict(r) for r in rows]
