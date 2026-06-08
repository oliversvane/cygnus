from uuid import UUID

import asyncpg


async def list_notifications(
    db: asyncpg.Connection,
    user_id: UUID,
    unread_only: bool = False,
    page: int = 1,
    page_size: int = 30,
) -> tuple[list[dict], int, int]:
    """Return paginated notifications. Also returns total and unread_count."""
    base_cond = "recipient_id = $1"
    values: list = [user_id]

    if unread_only:
        base_cond += " AND read_at IS NULL"

    total = await db.fetchval(
        f"SELECT COUNT(*) FROM notifications WHERE {base_cond}",
        *values,
    )
    unread_count = await db.fetchval(
        "SELECT COUNT(*) FROM notifications WHERE recipient_id = $1 AND read_at IS NULL",
        user_id,
    )

    offset = (page - 1) * page_size
    rows = await db.fetch(
        f"""
        SELECT id, notification_type, resource_type, resource_id,
               title, body, actor_id, workspace_id, read_at, created_at
        FROM notifications
        WHERE {base_cond}
        ORDER BY created_at DESC
        LIMIT ${len(values) + 1} OFFSET ${len(values) + 2}
        """,
        *values,
        page_size,
        offset,
    )
    return [dict(r) for r in rows], total, unread_count


async def mark_read(
    db: asyncpg.Connection,
    notification_id: UUID,
    user_id: UUID,
) -> None:
    result = await db.execute(
        """
        UPDATE notifications
        SET read_at = now()
        WHERE id = $1 AND recipient_id = $2 AND read_at IS NULL
        """,
        notification_id,
        user_id,
    )
    if result == "UPDATE 0":
        # May already be read; not an error
        pass


async def mark_all_read(
    db: asyncpg.Connection,
    user_id: UUID,
    workspace_id: UUID | None = None,
) -> int:
    """Mark all unread notifications as read. Returns count updated."""
    if workspace_id:
        result = await db.execute(
            """
            UPDATE notifications
            SET read_at = now()
            WHERE recipient_id = $1 AND workspace_id = $2 AND read_at IS NULL
            """,
            user_id,
            workspace_id,
        )
    else:
        result = await db.execute(
            "UPDATE notifications SET read_at = now() WHERE recipient_id = $1 AND read_at IS NULL",
            user_id,
        )
    # Extract count from "UPDATE N" string
    try:
        return int(result.split()[-1])
    except (IndexError, ValueError):
        return 0


async def create_notification(
    db: asyncpg.Connection,
    recipient_id: UUID,
    workspace_id: UUID | None,
    actor_id: UUID | None,
    notification_type: str,
    resource_type: str | None,
    resource_id: UUID | None,
    title: str,
    body: str | None = None,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO notifications
            (recipient_id, workspace_id, actor_id, notification_type,
             resource_type, resource_id, title, body)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        RETURNING id, notification_type, resource_type, resource_id,
                  title, body, actor_id, workspace_id, read_at, created_at
        """,
        recipient_id,
        workspace_id,
        actor_id,
        notification_type,
        resource_type,
        resource_id,
        title,
        body,
    )
    return dict(row)


async def get_preferences(
    db: asyncpg.Connection,
    user_id: UUID,
    workspace_id: UUID,
) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT user_id, workspace_id, channel, event_type, enabled, digest_enabled
        FROM notification_preferences
        WHERE user_id = $1 AND workspace_id = $2
        ORDER BY channel, event_type
        """,
        user_id,
        workspace_id,
    )
    return [dict(r) for r in rows]


async def update_preference(
    db: asyncpg.Connection,
    user_id: UUID,
    workspace_id: UUID,
    channel: str,
    event_type: str,
    data: dict,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO notification_preferences
            (user_id, workspace_id, channel, event_type, enabled, digest_enabled)
        VALUES ($1, $2, $3, $4, $5, $6)
        ON CONFLICT (user_id, workspace_id, channel, event_type)
        DO UPDATE SET
            enabled = EXCLUDED.enabled,
            digest_enabled = EXCLUDED.digest_enabled
        RETURNING user_id, workspace_id, channel, event_type, enabled, digest_enabled
        """,
        user_id,
        workspace_id,
        channel,
        event_type,
        data.get("enabled", True),
        data.get("digest_enabled", False),
    )
    return dict(row)


async def notify_watchers(
    db: asyncpg.Connection,
    issue_id: UUID,
    actor_id: UUID,
    event_type: str,
    title: str,
    body: str | None = None,
) -> None:
    """Create notifications for all watchers and assignees of an issue, excluding the actor."""
    issue = await db.fetchrow(
        "SELECT workspace_id, key FROM issues WHERE id = $1",
        issue_id,
    )
    if not issue:
        return

    # Collect unique recipient ids from watchers + assignees
    watcher_rows = await db.fetch(
        "SELECT user_id FROM issue_watchers WHERE issue_id = $1",
        issue_id,
    )
    assignee_rows = await db.fetch(
        "SELECT user_id FROM issue_assignees WHERE issue_id = $1",
        issue_id,
    )

    recipients: set[UUID] = set()
    for row in watcher_rows:
        recipients.add(row["user_id"])
    for row in assignee_rows:
        recipients.add(row["user_id"])

    # Exclude actor
    recipients.discard(actor_id)

    workspace_id = issue["workspace_id"]

    for recipient_id in recipients:
        # Check if the user has disabled in-app notifications for this event
        pref = await db.fetchrow(
            """
            SELECT enabled FROM notification_preferences
            WHERE user_id = $1 AND workspace_id = $2 AND channel = 'in_app' AND event_type = $3
            """,
            recipient_id, workspace_id, event_type,
        )
        # Default to enabled if no preference row exists
        if pref and not pref["enabled"]:
            continue

        await create_notification(
            db=db,
            recipient_id=recipient_id,
            workspace_id=workspace_id,
            actor_id=actor_id,
            notification_type=event_type,
            resource_type="issue",
            resource_id=issue_id,
            title=title,
            body=body,
        )
