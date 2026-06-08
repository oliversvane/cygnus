"""
Background worker process.

Run with:  python -m app.worker

Responsibilities:
- Poll for unsent email notifications and dispatch them via workspace SMTP.
"""

import asyncio
import logging

from app.config import settings
from app.database import close_pool, get_pool
from app.notifications.email import send_notification_email

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cygnus.worker")

# How often to poll for pending notifications (seconds)
POLL_INTERVAL = 30


async def process_pending_notifications() -> int:
    """
    Fetch notifications that have not yet been emailed and send them.

    Uses a simple `email_sent_at IS NULL` marker column if it exists, otherwise
    this function is a no-op skeleton until the schema column is added.

    Returns the number of notifications processed.
    """
    pool = await get_pool()
    processed = 0

    async with pool.acquire() as db:
        # Check whether the schema has the email_sent_at column.
        has_column = await db.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'notifications'
                  AND column_name = 'email_sent_at'
            )
            """
        )
        if not has_column:
            logger.debug("email_sent_at column not present yet; skipping email dispatch")
            return 0

        rows = await db.fetch(
            """
            SELECT n.id, n.recipient_id, n.workspace_id, n.notification_type,
                   n.title, n.body,
                   u.email AS recipient_email
            FROM notifications n
            JOIN auth.users u ON u.id = n.recipient_id
            WHERE n.email_sent_at IS NULL
            ORDER BY n.created_at
            LIMIT 50
            """
        )

        for row in rows:
            recipient_email = row["recipient_email"]
            if not recipient_email:
                # Mark as sent so we don't retry indefinitely
                await db.execute(
                    "UPDATE notifications SET email_sent_at = now() WHERE id = $1",
                    row["id"],
                )
                continue

            # Check if user has email notifications disabled for this event type
            pref = await db.fetchrow(
                """
                SELECT enabled FROM notification_preferences
                WHERE user_id = $1 AND workspace_id = $2
                  AND channel = 'email' AND event_type = $3
                """,
                row["recipient_id"],
                row["workspace_id"],
                row["notification_type"],
            )
            # Default to enabled if no preference row exists
            if pref and not pref["enabled"]:
                # Mark as sent (skipped) so we don't retry
                await db.execute(
                    "UPDATE notifications SET email_sent_at = now() WHERE id = $1",
                    row["id"],
                )
                logger.debug(
                    "Email disabled for %s/%s, skipping id=%s",
                    recipient_email, row["notification_type"], row["id"],
                )
                continue

            # Fetch SMTP config and slug from workspace settings
            smtp_config = None
            ws_slug = None
            if row["workspace_id"]:
                ws_row = await db.fetchrow(
                    "SELECT slug, settings FROM workspaces WHERE id = $1",
                    row["workspace_id"],
                )
                if ws_row:
                    ws_slug = ws_row["slug"]
                    ws_settings = ws_row["settings"]
                    if ws_settings:
                        if isinstance(ws_settings, str):
                            import json
                            ws_settings = json.loads(ws_settings)
                        smtp_config = ws_settings.get("smtp")

            ok = await send_notification_email(
                recipient_email=recipient_email,
                notification_type=row["notification_type"],
                title=row["title"],
                body=row["body"],
                smtp_config=smtp_config,
                workspace_slug=ws_slug,
            )

            if ok:
                await db.execute(
                    "UPDATE notifications SET email_sent_at = now() WHERE id = $1",
                    row["id"],
                )
                processed += 1
                logger.info("Sent notification email to %s (id=%s)", recipient_email, row["id"])
            else:
                logger.warning(
                    "Failed to send notification email to %s (id=%s)", recipient_email, row["id"]
                )

    return processed


async def main() -> None:
    logger.info(
        "Cygnus worker starting (environment=%s, poll_interval=%ds)",
        settings.environment,
        POLL_INTERVAL,
    )

    try:
        while True:
            try:
                n = await process_pending_notifications()
                if n:
                    logger.info("Processed %d pending notification(s)", n)
            except Exception:
                logger.exception("Error during notification processing")

            await asyncio.sleep(POLL_INTERVAL)
    finally:
        await close_pool()
        logger.info("Worker shut down")


if __name__ == "__main__":
    asyncio.run(main())
