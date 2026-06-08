import json
from uuid import UUID

import asyncpg

from app.exceptions import ForbiddenError, NotFoundError
from app.notifications.service import notify_watchers


def _extract_mentions(body: dict) -> list[str]:
    """Walk ProseMirror/TipTap JSON to find @mention marks with user_id attrs."""
    mentions: list[str] = []

    def walk(node):
        if not isinstance(node, dict):
            return
        if node.get("type") == "mention":
            attrs = node.get("attrs", {})
            uid = attrs.get("id") or attrs.get("user_id")
            if uid:
                mentions.append(str(uid))
        for child in node.get("content", []):
            walk(child)
        for mark in node.get("marks", []):
            walk(mark)

    walk(body)
    return list(set(mentions))


async def create_comment(
    db: asyncpg.Connection,
    issue_id: UUID,
    author_id: UUID,
    body: dict,
    parent_id: UUID | None = None,
) -> dict:
    """Insert a comment and extract any @mentions."""
    async with db.transaction():
        row = await db.fetchrow(
            """
            INSERT INTO comments (issue_id, author_id, parent_id, body)
            VALUES ($1, $2, $3, $4)
            RETURNING id, issue_id, author_id, parent_id, body,
                      edited_at, deleted_at, created_at, updated_at
            """,
            issue_id,
            author_id,
            parent_id,
            json.dumps(body),
        )
        comment_id = row["id"]

        # Extract and store mentions
        mention_ids = _extract_mentions(body)
        for uid_str in mention_ids:
            try:
                uid = UUID(uid_str)
                await db.execute(
                    """
                    INSERT INTO comment_mentions (comment_id, mentioned_user_id)
                    VALUES ($1, $2)
                    ON CONFLICT DO NOTHING
                    """,
                    comment_id,
                    uid,
                )
            except ValueError:
                pass

    author = await db.fetchrow(
        """
        SELECT email,
               raw_user_meta_data->>'display_name' as display_name,
               raw_user_meta_data->>'avatar_url' as avatar_url
        FROM auth.users WHERE id = $1
        """,
        author_id,
    )

    result = dict(row)
    result["body"] = body
    result["author_email"] = author["email"] if author else ""
    result["author_display_name"] = author["display_name"] if author else None
    result["author_avatar_url"] = author["avatar_url"] if author else None
    result["reactions"] = []

    # Notify watchers that a new comment was posted (outside the transaction)
    issue_row = await db.fetchrow("SELECT key, title FROM issues WHERE id = $1", issue_id)
    if issue_row:
        author_name = (author["display_name"] if author and author["display_name"] else
                       (author["email"] if author else "Someone"))
        await notify_watchers(
            db=db,
            issue_id=issue_id,
            actor_id=author_id,
            event_type="issue_commented",
            title=f"{author_name} commented on {issue_row['key']}: {issue_row['title']}",
        )

        # Send mention notifications for @-mentioned users
        for uid_str in mention_ids:
            try:
                uid = UUID(uid_str)
                if uid == author_id:
                    continue  # don't notify yourself
                from app.notifications.service import create_notification
                await create_notification(
                    db=db,
                    recipient_id=uid,
                    workspace_id=(await db.fetchval("SELECT workspace_id FROM issues WHERE id = $1", issue_id)),
                    actor_id=author_id,
                    notification_type="issue_mentioned",
                    resource_type="issue",
                    resource_id=issue_id,
                    title=f"{author_name} mentioned you in {issue_row['key']}: {issue_row['title']}",
                )
            except (ValueError, Exception):
                pass  # skip invalid UIDs or notification errors

    return result


async def list_comments(
    db: asyncpg.Connection,
    issue_id: UUID,
) -> list[dict]:
    """Return all non-deleted comments for an issue with their reactions."""
    rows = await db.fetch(
        """
        SELECT c.id, c.issue_id, c.author_id, c.parent_id, c.body,
               c.edited_at, c.deleted_at, c.created_at, c.updated_at,
               u.email as author_email,
               u.raw_user_meta_data->>'display_name' as author_display_name,
               u.raw_user_meta_data->>'avatar_url' as author_avatar_url
        FROM comments c
        JOIN auth.users u ON u.id = c.author_id
        WHERE c.issue_id = $1
        ORDER BY c.created_at
        """,
        issue_id,
    )

    result = []
    for row in rows:
        comment = dict(row)
        # Parse JSON body if stored as string
        if isinstance(comment["body"], str):
            try:
                comment["body"] = json.loads(comment["body"])
            except (json.JSONDecodeError, TypeError):
                comment["body"] = {"type": "doc", "content": []}

        # Fetch reactions
        reactions = await db.fetch(
            """
            SELECT emoji, user_id, COUNT(*) as count
            FROM comment_reactions
            WHERE comment_id = $1
            GROUP BY emoji, user_id
            ORDER BY emoji
            """,
            row["id"],
        )
        comment["reactions"] = [dict(r) for r in reactions]
        result.append(comment)
    return result


async def update_comment(
    db: asyncpg.Connection,
    comment_id: UUID,
    body: dict,
    editor_id: UUID,
) -> dict:
    """Update a comment's body. Only the original author may edit."""
    current = await db.fetchrow(
        "SELECT author_id, deleted_at FROM comments WHERE id = $1",
        comment_id,
    )
    if not current:
        raise NotFoundError("Comment")
    if current["deleted_at"] is not None:
        raise NotFoundError("Comment")
    if current["author_id"] != editor_id:
        raise ForbiddenError("Only the comment author can edit this comment")

    row = await db.fetchrow(
        """
        UPDATE comments
        SET body = $1, edited_at = now(), updated_at = now()
        WHERE id = $2
        RETURNING id, issue_id, author_id, parent_id, body,
                  edited_at, deleted_at, created_at, updated_at
        """,
        json.dumps(body),
        comment_id,
    )

    author = await db.fetchrow(
        """
        SELECT email,
               raw_user_meta_data->>'display_name' as display_name,
               raw_user_meta_data->>'avatar_url' as avatar_url
        FROM auth.users WHERE id = $1
        """,
        editor_id,
    )

    result = dict(row)
    result["body"] = body
    result["author_email"] = author["email"] if author else ""
    result["author_display_name"] = author["display_name"] if author else None
    result["author_avatar_url"] = author["avatar_url"] if author else None
    result["reactions"] = []
    return result


async def delete_comment(
    db: asyncpg.Connection,
    comment_id: UUID,
    deleter_id: UUID,
    is_admin: bool = False,
) -> None:
    """Soft-delete a comment. Only author or admin may delete."""
    current = await db.fetchrow(
        "SELECT author_id, deleted_at FROM comments WHERE id = $1",
        comment_id,
    )
    if not current or current["deleted_at"] is not None:
        raise NotFoundError("Comment")
    if current["author_id"] != deleter_id and not is_admin:
        raise ForbiddenError("Only the comment author or an admin can delete this comment")

    await db.execute(
        "UPDATE comments SET deleted_at = now(), updated_at = now() WHERE id = $1",
        comment_id,
    )


async def add_reaction(
    db: asyncpg.Connection,
    comment_id: UUID,
    user_id: UUID,
    emoji: str,
) -> None:
    await db.execute(
        """
        INSERT INTO comment_reactions (comment_id, user_id, emoji)
        VALUES ($1, $2, $3)
        ON CONFLICT (comment_id, user_id, emoji) DO NOTHING
        """,
        comment_id,
        user_id,
        emoji,
    )


async def remove_reaction(
    db: asyncpg.Connection,
    comment_id: UUID,
    user_id: UUID,
    emoji: str,
) -> None:
    await db.execute(
        "DELETE FROM comment_reactions WHERE comment_id = $1 AND user_id = $2 AND emoji = $3",
        comment_id,
        user_id,
        emoji,
    )
