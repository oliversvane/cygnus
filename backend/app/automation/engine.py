"""
Automation rule engine.
Evaluates conditions and executes actions against issues.
Supabase Realtime / pg_notify triggers are expected to call run_automation
after each issue mutation.
"""
import json
from uuid import UUID

import asyncpg

from app.notifications.service import create_notification


async def evaluate_condition(condition: dict, issue: dict) -> bool:
    """Evaluate a single condition against an issue dict."""
    field = condition.get("field")
    operator = condition.get("operator")
    value = condition.get("value")
    issue_value = issue.get(field)

    if operator == "equals":
        return str(issue_value) == str(value)
    elif operator == "not_equals":
        return str(issue_value) != str(value)
    elif operator == "in":
        return str(issue_value) in [str(v) for v in (value or [])]
    elif operator == "not_in":
        return str(issue_value) not in [str(v) for v in (value or [])]
    elif operator == "is_empty":
        return issue_value is None or issue_value == ""
    elif operator == "is_not_empty":
        return issue_value is not None and issue_value != ""
    elif operator == "contains":
        return str(value).lower() in str(issue_value or "").lower()
    elif operator == "greater_than":
        try:
            return float(issue_value or 0) > float(value)
        except (TypeError, ValueError):
            return False
    elif operator == "less_than":
        try:
            return float(issue_value or 0) < float(value)
        except (TypeError, ValueError):
            return False
    return False


async def execute_action(
    db: asyncpg.Connection,
    action: dict,
    issue_id: UUID,
    actor_id: UUID,
) -> None:
    """Execute a single automation action on an issue."""
    action_type = action.get("action_type")
    # Config fields may be nested under a "config" sub-dict (frontend pattern)
    # or provided at the top level (legacy). Support both.
    config = action.get("config") or {}

    def _get(key: str):
        """Read from config sub-dict first, fall back to top-level action dict."""
        return config.get(key) if config.get(key) is not None else action.get(key)

    # Normalize action type aliases sent by the frontend.
    if action_type == "assign_user":
        action_type = "set_assignee"
    elif action_type == "add_comment":
        action_type = "post_comment"

    if action_type == "set_status":
        status_id = _get("status_id")
        if status_id:
            await db.execute(
                "UPDATE issues SET status_id = $1, updated_at = now() WHERE id = $2",
                UUID(str(status_id)),
                issue_id,
            )

    elif action_type == "set_priority":
        priority = _get("priority")
        if priority:
            await db.execute(
                "UPDATE issues SET priority = $1, updated_at = now() WHERE id = $2",
                priority,
                issue_id,
            )

    elif action_type == "set_assignee":
        user_id = _get("user_id")
        if user_id:
            await db.execute(
                """
                INSERT INTO issue_assignees (issue_id, user_id, is_primary)
                VALUES ($1, $2, false)
                ON CONFLICT (issue_id, user_id) DO NOTHING
                """,
                issue_id,
                UUID(str(user_id)),
            )

    elif action_type == "remove_assignee":
        user_id = _get("user_id")
        if user_id:
            await db.execute(
                "DELETE FROM issue_assignees WHERE issue_id = $1 AND user_id = $2",
                issue_id,
                UUID(str(user_id)),
            )

    elif action_type == "add_label":
        label_id = _get("label_id")
        if label_id:
            await db.execute(
                """
                INSERT INTO issue_labels (issue_id, label_id)
                VALUES ($1, $2)
                ON CONFLICT DO NOTHING
                """,
                issue_id,
                UUID(str(label_id)),
            )

    elif action_type == "remove_label":
        label_id = _get("label_id")
        if label_id:
            await db.execute(
                "DELETE FROM issue_labels WHERE issue_id = $1 AND label_id = $2",
                issue_id,
                UUID(str(label_id)),
            )

    elif action_type == "post_comment":
        text = _get("text") or ""
        body = {
            "type": "doc",
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": text}],
                }
            ],
        }
        await db.execute(
            "INSERT INTO comments (issue_id, author_id, body) VALUES ($1, $2, $3)",
            issue_id,
            actor_id,
            json.dumps(body),
        )

    elif action_type == "send_notification":
        message = _get("text") or _get("message") or "Automation rule triggered."
        # Resolve workspace_id from the issue for the notification.
        row = await db.fetchrow(
            "SELECT workspace_id FROM issues WHERE id = $1",
            issue_id,
        )
        workspace_id = row["workspace_id"] if row else None
        await create_notification(
            db=db,
            recipient_id=actor_id,
            workspace_id=workspace_id,
            actor_id=None,
            notification_type="automation",
            resource_type="issue",
            resource_id=issue_id,
            title="Automation rule triggered.",
            body=message,
        )

    elif action_type == "set_due_date":
        due_date = _get("due_date")
        if due_date:
            await db.execute(
                "UPDATE issues SET due_date = $1, updated_at = now() WHERE id = $2",
                due_date,
                issue_id,
            )

    elif action_type == "set_sprint":
        sprint_id = _get("sprint_id")
        if sprint_id:
            await db.execute(
                "UPDATE issues SET sprint_id = $1, updated_at = now() WHERE id = $2",
                UUID(str(sprint_id)),
                issue_id,
            )
            await db.execute(
                """
                INSERT INTO sprint_issues (sprint_id, issue_id)
                VALUES ($1, $2)
                ON CONFLICT (sprint_id, issue_id) DO NOTHING
                """,
                UUID(str(sprint_id)),
                issue_id,
            )


async def run_automation(
    db: asyncpg.Connection,
    project_id: UUID,
    trigger_type: str,
    issue: dict,
    actor_id: UUID,
) -> None:
    """
    Check all enabled automation rules for the given trigger type,
    evaluate conditions, and execute matching rule actions.
    """
    rules = await db.fetch(
        """
        SELECT id, conditions, actions
        FROM automation_rules
        WHERE project_id = $1 AND trigger_type = $2 AND enabled = true
        ORDER BY created_at
        """,
        project_id,
        trigger_type,
    )

    issue_id = UUID(str(issue["id"]))

    for rule in rules:
        conditions = rule["conditions"] or []
        # Parse JSON if stored as string
        if isinstance(conditions, str):
            try:
                conditions = json.loads(conditions)
            except json.JSONDecodeError:
                conditions = []

        actions = rule["actions"] or []
        if isinstance(actions, str):
            try:
                actions = json.loads(actions)
            except json.JSONDecodeError:
                actions = []

        all_match = True
        for condition in conditions:
            if not await evaluate_condition(condition, issue):
                all_match = False
                break

        run_status = "skipped"
        detail: dict = {}

        if all_match:
            try:
                for action in actions:
                    await execute_action(db, action, issue_id, actor_id)
                run_status = "success"
            except Exception as exc:
                run_status = "failure"
                detail = {"error": str(exc)}

        # Update rule metadata and write run log
        await db.execute(
            "UPDATE automation_rules SET last_run_at = now(), run_count = run_count + 1 WHERE id = $1",
            rule["id"],
        )
        await db.execute(
            """
            INSERT INTO automation_run_log (rule_id, issue_id, status, detail)
            VALUES ($1, $2, $3, $4)
            """,
            rule["id"],
            issue_id,
            run_status,
            json.dumps(detail),
        )
