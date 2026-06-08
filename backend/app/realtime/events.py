"""
Helpers to broadcast events via pg_notify.
Supabase Realtime picks up NOTIFY calls from Postgres and broadcasts to subscribed clients.
"""
import json
from uuid import UUID

import asyncpg


async def broadcast_issue_event(
    db: asyncpg.Connection,
    project_id: UUID,
    event_type: str,
    payload: dict,
) -> None:
    """Broadcast an issue event to the project realtime channel."""
    message = json.dumps(
        {
            "type": event_type,
            "project_id": str(project_id),
            **{k: (str(v) if isinstance(v, UUID) else v) for k, v in payload.items()},
        }
    )
    await db.execute("SELECT pg_notify($1, $2)", "realtime", message)


async def broadcast_notification(
    db: asyncpg.Connection,
    user_id: UUID,
    notification: dict,
) -> None:
    """Broadcast a notification to the user's personal realtime channel."""
    message = json.dumps(
        {
            "type": "notification",
            "user_id": str(user_id),
            **{k: (str(v) if isinstance(v, UUID) else v) for k, v in notification.items()},
        }
    )
    await db.execute("SELECT pg_notify($1, $2)", "realtime", message)


async def broadcast_comment_event(
    db: asyncpg.Connection,
    issue_id: UUID,
    project_id: UUID,
    event_type: str,
    payload: dict,
) -> None:
    """Broadcast a comment event (new/edited/deleted) to the issue channel."""
    message = json.dumps(
        {
            "type": event_type,
            "issue_id": str(issue_id),
            "project_id": str(project_id),
            **{k: (str(v) if isinstance(v, UUID) else v) for k, v in payload.items()},
        }
    )
    await db.execute("SELECT pg_notify($1, $2)", "realtime", message)
