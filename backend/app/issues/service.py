import json
from datetime import timedelta
from uuid import UUID

import asyncpg

from app.automation.engine import run_automation
from app.exceptions import ConflictError, NotFoundError, ValidationError
from app.issues.activity import log_issue_event
from app.issues.custom_fields import get_issue_custom_fields
from app.issues.schemas import IssueCreate, IssueUpdate
from app.notifications.service import notify_watchers

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _coerce_intervals(d: dict) -> dict:
    """Convert asyncpg timedelta values (interval columns) to integer seconds.

    The DB schema stores estimate_time and time_logged as interval; asyncpg
    returns timedelta objects, but the IssueResponse schema expects int | None.
    """
    for key in ("time_logged", "estimate_time"):
        val = d.get(key)
        if isinstance(val, timedelta):
            d[key] = int(val.total_seconds())
    return d

async def _get_status(db: asyncpg.Connection, status_id) -> dict | None:
    if not status_id:
        return None
    row = await db.fetchrow(
        "SELECT id, name, color, category FROM statuses WHERE id = $1", status_id
    )
    return dict(row) if row else None


async def _get_issue_type(db: asyncpg.Connection, issue_type_id) -> dict | None:
    if not issue_type_id:
        return None
    row = await db.fetchrow(
        "SELECT id, name, icon, color FROM issue_types WHERE id = $1", issue_type_id
    )
    return dict(row) if row else None


async def _validate_transition(
    db: asyncpg.Connection,
    current_status_id,
    new_status_id: UUID,
) -> None:
    """Raise ValidationError if the transition is not permitted.

    The check is skipped when no transitions are defined for the workflow at all
    (backwards-compatibility: an empty transition table means anything goes).
    """
    # Determine the workflow for the new status
    workflow_id = await db.fetchval(
        "SELECT workflow_id FROM statuses WHERE id = $1",
        new_status_id,
    )
    if not workflow_id:
        return  # unknown status — let DB constraints handle it

    # If no transitions are configured for this workflow, allow everything
    transition_count = await db.fetchval(
        "SELECT COUNT(*) FROM workflow_transitions WHERE workflow_id = $1",
        workflow_id,
    )
    if not transition_count:
        return

    # Check whether an explicit transition (or a wildcard) permits this move
    transition = await db.fetchrow(
        """
        SELECT id FROM workflow_transitions
        WHERE workflow_id = $1
          AND (from_status_id = $2 OR from_status_id IS NULL)
          AND to_status_id = $3
        """,
        workflow_id,
        current_status_id,
        new_status_id,
    )
    if not transition:
        raise ValidationError("Transition not allowed by workflow configuration")


async def _get_assignees(db: asyncpg.Connection, issue_id: UUID) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT ia.user_id, ia.is_primary,
               u.email,
               u.raw_user_meta_data->>'display_name' as display_name,
               u.raw_user_meta_data->>'avatar_url' as avatar_url
        FROM issue_assignees ia
        JOIN auth.users u ON u.id = ia.user_id
        WHERE ia.issue_id = $1
        ORDER BY ia.is_primary DESC, ia.assigned_at
        """,
        issue_id,
    )
    return [dict(r) for r in rows]


async def _get_labels(db: asyncpg.Connection, issue_id: UUID) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT l.id, l.name, l.color
        FROM issue_labels il
        JOIN labels l ON l.id = il.label_id
        WHERE il.issue_id = $1
        """,
        issue_id,
    )
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

async def create_issue(
    db: asyncpg.Connection,
    project_id: UUID,
    workspace_id: UUID,
    data: IssueCreate,
    reporter_id: UUID,
) -> dict:
    """Create an issue, wire up assignees and labels, log the creation event.

    Notes:
    - project_key, seq_num, and key are populated by the BEFORE INSERT trigger
      (set_issue_seq_before_insert); do NOT insert them explicitly.
    - key is a GENERATED ALWAYS AS column; inserting into it raises an error.
    - priority and severity are NOT NULL enums; default to 'none' if omitted.
    """
    async with db.transaction():
        issue = await db.fetchrow(
            """
            INSERT INTO issues (
                workspace_id, project_id, issue_type_id, parent_id, epic_id,
                title, description,
                status_id, priority, severity, estimate_points,
                due_date, reporter_id, sprint_id
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7,
                    $8, $9, $10, $11, $12, $13, $14)
            RETURNING id, workspace_id, project_id, issue_type_id, parent_id, epic_id,
                      key, title, description, status_id, priority, severity,
                      estimate_points, estimate_time, time_logged, due_date,
                      reporter_id, sprint_id, rank, archived_at, created_at, updated_at
            """,
            workspace_id,
            project_id,
            data.issue_type_id,
            data.parent_id,
            data.epic_id,
            data.title,
            data.description,
            data.status_id,
            data.priority or "none",
            data.severity or "none",
            data.estimate_points,
            data.due_date,
            reporter_id,
            data.sprint_id,
        )

        issue_id = issue["id"]

        # Validate assignees are workspace members before inserting
        for uid in data.assignee_ids:
            member = await db.fetchval(
                "SELECT 1 FROM workspace_members WHERE workspace_id = $1 AND user_id = $2",
                workspace_id, uid,
            )
            if not member:
                raise ValidationError("User is not a workspace member")

        # Validate labels belong to this workspace before inserting
        for lid in data.label_ids:
            label = await db.fetchval(
                "SELECT 1 FROM labels WHERE id = $1 AND workspace_id = $2",
                lid, workspace_id,
            )
            if not label:
                raise ValidationError("Label does not belong to this workspace")

        # Assignees
        for uid in data.assignee_ids:
            is_primary = uid == data.assignee_ids[0]
            await db.execute(
                """
                INSERT INTO issue_assignees (issue_id, user_id, is_primary)
                VALUES ($1, $2, $3)
                ON CONFLICT (issue_id, user_id) DO NOTHING
                """,
                issue_id,
                uid,
                is_primary,
            )

        # Labels
        for lid in data.label_ids:
            await db.execute(
                "INSERT INTO issue_labels (issue_id, label_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
                issue_id,
                lid,
            )

        # Sprint
        if data.sprint_id:
            await db.execute(
                """
                INSERT INTO sprint_issues (sprint_id, issue_id)
                VALUES ($1, $2)
                ON CONFLICT (sprint_id, issue_id) DO NOTHING
                """,
                data.sprint_id,
                issue_id,
            )

        await log_issue_event(
            db, issue_id, reporter_id, "issue_created",
            new_value=issue["key"],
        )

    result = _coerce_intervals(dict(issue))
    result["assignees"] = await _get_assignees(db, issue_id)
    result["labels"] = await _get_labels(db, issue_id)
    result["status"] = await _get_status(db, result.get("status_id"))
    result["issue_type"] = await _get_issue_type(db, result.get("issue_type_id"))

    # Notify assignees that a new issue has been assigned to them
    if data.assignee_ids:
        await notify_watchers(
            db=db,
            issue_id=issue_id,
            actor_id=reporter_id,
            event_type="issue_assigned",
            title=f"You were assigned to {issue['key']}: {issue['title']}",
        )

    # Run automation rules for newly created issues
    await run_automation(
        db=db,
        project_id=project_id,
        trigger_type="issue_created",
        issue=result,
        actor_id=reporter_id,
    )

    return result


async def list_issues(
    db: asyncpg.Connection,
    project_id: UUID,
    filters: dict,
    page: int = 1,
    page_size: int = 50,
) -> tuple[list[dict], int]:
    """Return paginated issues filtered by optional criteria."""
    conditions = ["i.project_id = $1", "i.archived_at IS NULL"]
    values: list = [project_id]
    idx = 2

    if filters.get("status_id"):
        conditions.append(f"i.status_id = ${idx}")
        values.append(filters["status_id"])
        idx += 1
    if filters.get("priority"):
        conditions.append(f"i.priority = ANY(${idx})")
        values.append(list(filters["priority"]))
        idx += 1
    if filters.get("assignee_id"):
        conditions.append(
            f"EXISTS (SELECT 1 FROM issue_assignees ia WHERE ia.issue_id = i.id AND ia.user_id = ${idx})"
        )
        values.append(filters["assignee_id"])
        idx += 1
    if filters.get("label_ids"):
        conditions.append(
            f"EXISTS (SELECT 1 FROM issue_labels il WHERE il.issue_id = i.id AND il.label_id = ANY(${idx}))"
        )
        values.append(list(filters["label_ids"]))
        idx += 1
    if filters.get("sprint_id"):
        conditions.append(f"i.sprint_id = ${idx}")
        values.append(filters["sprint_id"])
        idx += 1
    if filters.get("epic_id"):
        conditions.append(f"i.epic_id = ${idx}")
        values.append(filters["epic_id"])
        idx += 1
    if filters.get("parent_key"):
        conditions.append(
            f"i.parent_id = (SELECT id FROM issues WHERE key = ${idx} AND project_id = $1)"
        )
        values.append(filters["parent_key"])
        idx += 1
    if filters.get("query"):
        conditions.append(f"i.title ILIKE ${idx}")
        values.append(f"%{filters['query']}%")
        idx += 1

    where_clause = " AND ".join(conditions)

    total = await db.fetchval(
        f"SELECT COUNT(*) FROM issues i WHERE {where_clause}",
        *values,
    )

    offset = (page - 1) * page_size
    rows = await db.fetch(
        f"""
        SELECT i.id, i.workspace_id, i.project_id, i.key, i.title, i.description,
               i.issue_type_id, i.parent_id, i.epic_id, i.status_id, i.priority,
               i.severity, i.estimate_points, i.estimate_time, i.time_logged,
               i.due_date, i.reporter_id, i.sprint_id, i.rank,
               i.archived_at, i.created_at, i.updated_at,
               (SELECT p2.key FROM issues p2 WHERE p2.id = i.parent_id) AS parent_key
        FROM issues i
        WHERE {where_clause}
        ORDER BY NULLIF(i.rank, '') NULLS LAST, i.created_at DESC
        LIMIT ${idx} OFFSET ${idx + 1}
        """,
        *values,
        page_size,
        offset,
    )

    result = []
    for row in rows:
        item = _coerce_intervals(dict(row))
        item["assignees"] = await _get_assignees(db, row["id"])
        item["labels"] = await _get_labels(db, row["id"])
        item["status"] = await _get_status(db, item.get("status_id"))
        item["issue_type"] = await _get_issue_type(db, item.get("issue_type_id"))
        result.append(item)

    return result, total


async def get_issue(
    db: asyncpg.Connection,
    issue_key: str,
    project_id: UUID,
) -> dict:
    """Fetch full issue detail by key."""
    row = await db.fetchrow(
        """
        SELECT i.id, i.workspace_id, i.project_id, i.key, i.title, i.description,
               i.issue_type_id, i.parent_id, i.epic_id, i.status_id, i.priority,
               i.severity, i.estimate_points, i.estimate_time, i.time_logged,
               i.due_date, i.reporter_id, i.sprint_id, i.rank,
               i.archived_at, i.created_at, i.updated_at
        FROM issues i
        WHERE i.key = $1 AND i.project_id = $2
        """,
        issue_key,
        project_id,
    )
    if not row:
        raise NotFoundError("Issue")

    issue = _coerce_intervals(dict(row))
    issue_id = issue["id"]

    issue["assignees"] = await _get_assignees(db, issue_id)
    issue["labels"] = await _get_labels(db, issue_id)
    issue["status"] = await _get_status(db, issue.get("status_id"))
    issue["issue_type"] = await _get_issue_type(db, issue.get("issue_type_id"))
    issue["custom_fields"] = await get_issue_custom_fields(db, issue_id)

    issue["comments_count"] = await db.fetchval(
        "SELECT COUNT(*) FROM comments WHERE issue_id = $1 AND deleted_at IS NULL",
        issue_id,
    )
    issue["watchers_count"] = await db.fetchval(
        "SELECT COUNT(*) FROM issue_watchers WHERE issue_id = $1",
        issue_id,
    )
    issue["checklist_count"] = await db.fetchval(
        "SELECT COUNT(*) FROM checklist_items ci JOIN checklists c ON c.id = ci.checklist_id WHERE c.issue_id = $1",
        issue_id,
    )

    return issue


async def update_issue(
    db: asyncpg.Connection,
    issue_id: UUID,
    data: IssueUpdate,
    actor_id: UUID,
) -> dict:
    """Partially update an issue, writing activity log entries for each changed field."""
    current = await db.fetchrow(
        """
        SELECT id, workspace_id, project_id, key, title, description,
               issue_type_id, parent_id, epic_id, status_id, priority,
               severity, estimate_points, estimate_time, due_date,
               triage_status, environment, affected_version, sprint_id, rank
        FROM issues WHERE id = $1
        """,
        issue_id,
    )
    if not current:
        raise NotFoundError("Issue")

    fields = []
    values: list = []
    idx = 1
    changed: list[tuple[str, str | None, str | None]] = []
    set_fields = data.model_fields_set

    def _track(field: str, new_val):
        """Track a field update. Uses model_fields_set to distinguish explicit
        None (clear the field) from an omitted field (skip the field)."""
        nonlocal idx
        if field not in set_fields:
            return
        old_val = current[field]
        # Allow explicit None to clear nullable fields
        if new_val is None:
            if old_val is not None:
                fields.append(f"{field} = ${idx}")
                values.append(None)
                changed.append((field, str(old_val), None))
                idx += 1
        elif str(new_val) != str(old_val or ""):
            fields.append(f"{field} = ${idx}")
            values.append(new_val)
            changed.append((field, str(old_val) if old_val is not None else None, str(new_val)))
            idx += 1

    _track("title", data.title)
    _track("status_id", data.status_id)
    _track("priority", data.priority)
    _track("severity", data.severity)
    _track("issue_type_id", data.issue_type_id)
    _track("parent_id", data.parent_id)
    _track("epic_id", data.epic_id)
    _track("due_date", data.due_date)
    _track("estimate_points", data.estimate_points)
    # Convert seconds (int from frontend) to timedelta for the interval column
    est_time = timedelta(seconds=data.estimate_time) if data.estimate_time is not None else None
    _track("estimate_time", est_time)
    _track("triage_status", data.triage_status)
    _track("environment", data.environment)
    _track("affected_version", data.affected_version)
    _track("sprint_id", data.sprint_id)
    _track("rank", data.rank)

    if data.description is not None:
        old_desc = current["description"]
        # Compare by serialising both to canonical JSON so dict == dict works
        new_serial = json.dumps(data.description, sort_keys=True)
        old_serial = json.dumps(old_desc, sort_keys=True) if old_desc else None
        if new_serial != old_serial:
            fields.append(f"description = ${idx}")
            values.append(data.description)  # asyncpg codec handles encoding
            changed.append(("description", None, None))  # don't store full JSON in log
            idx += 1

    # Validate and populate lifecycle timestamps when status changes
    if "status_id" in set_fields and data.status_id is not None:
        if data.status_id != current["status_id"]:
            await _validate_transition(db, current["status_id"], data.status_id)
        new_status = await _get_status(db, data.status_id)
        if new_status:
            cat = new_status.get("category")
            if cat == "in_progress" and current.get("started_at") is None:
                fields.append("started_at = now()")
            if cat == "done" and current.get("completed_at") is None:
                fields.append("completed_at = now()")
            # Clear completed_at if moving back from done
            if cat != "done" and current.get("completed_at") is not None:
                fields.append("completed_at = NULL")

    if not fields:
        # Nothing changed
        row = await db.fetchrow("SELECT * FROM issues WHERE id = $1", issue_id)
        result = _coerce_intervals(dict(row))
        result["assignees"] = await _get_assignees(db, issue_id)
        result["labels"] = await _get_labels(db, issue_id)
        result["status"] = await _get_status(db, result.get("status_id"))
        result["issue_type"] = await _get_issue_type(db, result.get("issue_type_id"))
        return result

    fields.append("updated_at = now()")
    values.append(issue_id)

    query = f"""
        UPDATE issues
        SET {", ".join(fields)}
        WHERE id = ${idx}
        RETURNING id, workspace_id, project_id, key, title, description,
                  issue_type_id, parent_id, epic_id, status_id, priority,
                  severity, estimate_points, estimate_time, time_logged,
                  due_date, reporter_id, sprint_id, rank,
                  archived_at, created_at, updated_at
    """

    async with db.transaction():
        row = await db.fetchrow(query, *values)
        for field_name, old_v, new_v in changed:
            await log_issue_event(
                db, issue_id, actor_id, f"field_changed:{field_name}",
                old_value=old_v, new_value=new_v,
            )

    result = _coerce_intervals(dict(row))
    result["assignees"] = await _get_assignees(db, issue_id)
    result["labels"] = await _get_labels(db, issue_id)
    result["status"] = await _get_status(db, result.get("status_id"))
    result["issue_type"] = await _get_issue_type(db, result.get("issue_type_id"))
    result["parent_key"] = await db.fetchval(
        "SELECT key FROM issues WHERE id = $1", result.get("parent_id"),
    ) if result.get("parent_id") else None

    # Cascade sprint changes to sub-items
    if "sprint_id" in set_fields:
        new_sprint = data.sprint_id
        await db.execute(
            "UPDATE issues SET sprint_id = $1, updated_at = now() WHERE parent_id = $2 AND archived_at IS NULL",
            new_sprint, issue_id,
        )

    # Notify watchers for significant field changes (outside the transaction)
    issue_key = row["key"]
    issue_title = row["title"]

    for field_name, old_v, new_v in changed:
        if field_name == "status_id":
            new_status = result.get("status") or {}
            status_name = new_status.get("name", new_v) if new_status else new_v
            await notify_watchers(
                db=db,
                issue_id=issue_id,
                actor_id=actor_id,
                event_type="issue_status_changed",
                title=f"{issue_key} status changed to {status_name}",
                body=issue_title,
            )
        elif field_name == "priority":
            await notify_watchers(
                db=db,
                issue_id=issue_id,
                actor_id=actor_id,
                event_type="issue_priority_changed",
                title=f"{issue_key} priority changed to {new_v}",
                body=issue_title,
            )

    # Check if assignees changed (assignee_ids lives in the junction table, not in
    # the scalar changed list — but if we got here, notify existing assignees)
    if "assignee_ids" in (data.model_fields_set or set()):
        await notify_watchers(
            db=db,
            issue_id=issue_id,
            actor_id=actor_id,
            event_type="issue_assigned",
            title=f"You were assigned to {issue_key}: {issue_title}",
        )

    # Run automation rules for updated issues
    await run_automation(
        db=db,
        project_id=row["project_id"],
        trigger_type="issue_updated",
        issue=result,
        actor_id=actor_id,
    )

    return result


async def delete_issue(
    db: asyncpg.Connection,
    issue_id: UUID,
) -> None:
    """Soft-delete an issue by setting archived_at."""
    result = await db.execute(
        "UPDATE issues SET archived_at = now(), updated_at = now() WHERE id = $1",
        issue_id,
    )
    if result == "UPDATE 0":
        raise NotFoundError("Issue")


async def add_relation(
    db: asyncpg.Connection,
    issue_id: UUID,
    target_issue_id: UUID,
    relation_type: str,
    actor_id: UUID,
) -> dict:
    """Add a relation between two issues. Also inserts the inverse relation."""
    INVERSE = {
        "blocks": "is_blocked_by",
        "is_blocked_by": "blocks",
        "duplicates": "is_duplicated_by",
        "is_duplicated_by": "duplicates",
        "relates_to": "relates_to",
        "clones": "is_cloned_by",
        "is_cloned_by": "clones",
    }
    inverse_type = INVERSE.get(relation_type, "relates_to")

    async with db.transaction():
        row = await db.fetchrow(
            """
            INSERT INTO issue_relations (source_id, target_id, relation_type, created_by)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (source_id, target_id, relation_type) DO NOTHING
            RETURNING id, source_id, target_id, relation_type
            """,
            issue_id,
            target_issue_id,
            relation_type,
            actor_id,
        )
        if row:
            # Insert inverse only if it's different directionally
            await db.execute(
                """
                INSERT INTO issue_relations (source_id, target_id, relation_type, created_by)
                VALUES ($1, $2, $3, $4)
                ON CONFLICT (source_id, target_id, relation_type) DO NOTHING
                """,
                target_issue_id,
                issue_id,
                inverse_type,
                actor_id,
            )

    if not row:
        raise ConflictError("Relation already exists")

    target = await db.fetchrow("SELECT key FROM issues WHERE id = $1", target_issue_id)
    return {
        "id": row["id"],
        "source_id": row["source_id"],
        "target_id": row["target_id"],
        "target_key": target["key"] if target else "",
        "relation_type": row["relation_type"],
    }


async def remove_relation(
    db: asyncpg.Connection,
    relation_id: UUID,
) -> None:
    """Delete an issue relation and its inverse."""
    relation = await db.fetchrow(
        "SELECT source_id, target_id, relation_type FROM issue_relations WHERE id = $1",
        relation_id,
    )
    if not relation:
        raise NotFoundError("Relation")

    INVERSE = {
        "blocks": "is_blocked_by",
        "is_blocked_by": "blocks",
        "duplicates": "is_duplicated_by",
        "is_duplicated_by": "duplicates",
        "relates_to": "relates_to",
        "clones": "is_cloned_by",
        "is_cloned_by": "clones",
    }
    inverse_type = INVERSE.get(relation["relation_type"], "relates_to")

    async with db.transaction():
        await db.execute("DELETE FROM issue_relations WHERE id = $1", relation_id)
        await db.execute(
            """
            DELETE FROM issue_relations
            WHERE source_id = $1 AND target_id = $2 AND relation_type = $3
            """,
            relation["target_id"],
            relation["source_id"],
            inverse_type,
        )


async def add_assignee(
    db: asyncpg.Connection,
    issue_id: UUID,
    user_id: UUID,
    workspace_id: UUID,
    is_primary: bool = False,
) -> None:
    member = await db.fetchval(
        "SELECT 1 FROM workspace_members WHERE workspace_id = $1 AND user_id = $2",
        workspace_id, user_id,
    )
    if not member:
        raise ValidationError("User is not a workspace member")
    await db.execute(
        """
        INSERT INTO issue_assignees (issue_id, user_id, is_primary)
        VALUES ($1, $2, $3)
        ON CONFLICT (issue_id, user_id) DO UPDATE SET is_primary = EXCLUDED.is_primary
        """,
        issue_id,
        user_id,
        is_primary,
    )


async def remove_assignee(
    db: asyncpg.Connection,
    issue_id: UUID,
    user_id: UUID,
) -> None:
    await db.execute(
        "DELETE FROM issue_assignees WHERE issue_id = $1 AND user_id = $2",
        issue_id,
        user_id,
    )


async def watch_issue(
    db: asyncpg.Connection,
    issue_id: UUID,
    user_id: UUID,
) -> None:
    await db.execute(
        """
        INSERT INTO issue_watchers (issue_id, user_id)
        VALUES ($1, $2)
        ON CONFLICT (issue_id, user_id) DO NOTHING
        """,
        issue_id,
        user_id,
    )


async def unwatch_issue(
    db: asyncpg.Connection,
    issue_id: UUID,
    user_id: UUID,
) -> None:
    await db.execute(
        "DELETE FROM issue_watchers WHERE issue_id = $1 AND user_id = $2",
        issue_id,
        user_id,
    )


async def move_issue(
    db: asyncpg.Connection,
    issue_id: UUID,
    new_status_id: UUID | None,
    new_rank: str | None,
    actor_id: UUID,
) -> dict:
    """Update status and/or rank of an issue."""
    current = await db.fetchrow(
        "SELECT id, status_id, rank, key, started_at, completed_at FROM issues WHERE id = $1",
        issue_id,
    )
    if not current:
        raise NotFoundError("Issue")

    fields = []
    values: list = []
    idx = 1
    changed = []

    if new_status_id is not None and new_status_id != current["status_id"]:
        await _validate_transition(db, current["status_id"], new_status_id)
        fields.append(f"status_id = ${idx}")
        values.append(new_status_id)
        changed.append(("status_id", str(current["status_id"]), str(new_status_id)))
        idx += 1

        # Lifecycle timestamps
        new_status = await _get_status(db, new_status_id)
        if new_status:
            cat = new_status.get("category")
            if cat == "in_progress" and current.get("started_at") is None:
                fields.append("started_at = now()")
            if cat == "done" and current.get("completed_at") is None:
                fields.append("completed_at = now()")
            if cat != "done" and current.get("completed_at") is not None:
                fields.append("completed_at = NULL")

    if new_rank is not None and new_rank != current["rank"]:
        fields.append(f"rank = ${idx}")
        values.append(new_rank)
        idx += 1

    if not fields:
        row = await db.fetchrow("SELECT * FROM issues WHERE id = $1", issue_id)
        result = _coerce_intervals(dict(row))
        result["assignees"] = await _get_assignees(db, issue_id)
        result["labels"] = await _get_labels(db, issue_id)
        result["status"] = await _get_status(db, result.get("status_id"))
        result["issue_type"] = await _get_issue_type(db, result.get("issue_type_id"))
        return result

    fields.append("updated_at = now()")
    values.append(issue_id)

    async with db.transaction():
        row = await db.fetchrow(
            f"""
            UPDATE issues SET {", ".join(fields)}
            WHERE id = ${idx}
            RETURNING id, workspace_id, project_id, key, title, description,
                      issue_type_id, parent_id, epic_id, status_id, priority,
                      severity, estimate_points, estimate_time, time_logged,
                      due_date, reporter_id, sprint_id, rank,
                      archived_at, created_at, updated_at
            """,
            *values,
        )
        for field_name, old_v, new_v in changed:
            await log_issue_event(
                db, issue_id, actor_id, f"field_changed:{field_name}",
                old_value=old_v, new_value=new_v,
            )

    result = _coerce_intervals(dict(row))
    result["assignees"] = await _get_assignees(db, issue_id)
    result["labels"] = await _get_labels(db, issue_id)
    result["status"] = await _get_status(db, result.get("status_id"))
    result["issue_type"] = await _get_issue_type(db, result.get("issue_type_id"))

    # Notify watchers of status change (outside the transaction)
    if new_status_id is not None and new_status_id != current["status_id"]:
        new_status = result.get("status") or {}
        status_name = new_status.get("name", str(new_status_id)) if new_status else str(new_status_id)
        await notify_watchers(
            db=db,
            issue_id=issue_id,
            actor_id=actor_id,
            event_type="issue_status_changed",
            title=f"{current['key']} status changed to {status_name}",
            body=row["title"],
        )

    # Run automation rules triggered by the move
    await run_automation(
        db=db,
        project_id=row["project_id"],
        trigger_type="issue_updated",
        issue=result,
        actor_id=actor_id,
    )

    return result


async def add_issue_label(
    db: asyncpg.Connection,
    issue_id: UUID,
    label_id: UUID,
) -> None:
    """Attach a label to an issue (idempotent)."""
    await db.execute(
        "INSERT INTO issue_labels (issue_id, label_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
        issue_id,
        label_id,
    )


async def remove_issue_label(
    db: asyncpg.Connection,
    issue_id: UUID,
    label_id: UUID,
) -> None:
    """Detach a label from an issue."""
    await db.execute(
        "DELETE FROM issue_labels WHERE issue_id = $1 AND label_id = $2",
        issue_id,
        label_id,
    )


# ---------------------------------------------------------------------------
# Checklists
# ---------------------------------------------------------------------------

async def get_checklists(db: asyncpg.Connection, issue_id: UUID) -> list[dict]:
    rows = await db.fetch(
        "SELECT id, issue_id, title, position FROM checklists WHERE issue_id = $1 ORDER BY position, created_at",
        issue_id,
    )
    result = []
    for row in rows:
        cl = dict(row)
        items = await db.fetch(
            """SELECT id, checklist_id, text, checked, position
               FROM checklist_items WHERE checklist_id = $1
               ORDER BY position, created_at""",
            row["id"],
        )
        cl["items"] = [dict(i) for i in items]
        result.append(cl)
    return result


async def create_checklist(
    db: asyncpg.Connection, issue_id: UUID, title: str, position: int = 0,
) -> dict:
    row = await db.fetchrow(
        """INSERT INTO checklists (issue_id, title, position)
           VALUES ($1, $2, $3)
           RETURNING id, issue_id, title, position""",
        issue_id, title, position,
    )
    result = dict(row)
    result["items"] = []
    return result


async def delete_checklist(db: asyncpg.Connection, checklist_id: UUID) -> None:
    await db.execute("DELETE FROM checklists WHERE id = $1", checklist_id)


async def add_checklist_item(
    db: asyncpg.Connection, checklist_id: UUID, text: str, position: int = 0,
) -> dict:
    row = await db.fetchrow(
        """INSERT INTO checklist_items (checklist_id, text, position)
           VALUES ($1, $2, $3)
           RETURNING id, checklist_id, text, checked, position""",
        checklist_id, text, position,
    )
    return dict(row)


async def update_checklist_item(
    db: asyncpg.Connection, item_id: UUID,
    text: str | None, checked: bool | None, position: int | None,
) -> dict:
    fields = []
    values: list = []
    idx = 1
    if text is not None:
        fields.append(f"text = ${idx}")
        values.append(text)
        idx += 1
    if checked is not None:
        fields.append(f"checked = ${idx}")
        values.append(checked)
        idx += 1
    if position is not None:
        fields.append(f"position = ${idx}")
        values.append(position)
        idx += 1
    if not fields:
        row = await db.fetchrow(
            """SELECT id, checklist_id, text, checked, position
               FROM checklist_items WHERE id = $1""",
            item_id,
        )
        return dict(row)
    values.append(item_id)
    row = await db.fetchrow(
        f"""UPDATE checklist_items SET {', '.join(fields)}
            WHERE id = ${idx}
            RETURNING id, checklist_id, text, checked, position""",
        *values,
    )
    return dict(row)


async def delete_checklist_item(db: asyncpg.Connection, item_id: UUID) -> None:
    await db.execute("DELETE FROM checklist_items WHERE id = $1", item_id)


async def is_watching(db: asyncpg.Connection, issue_id: UUID, user_id: UUID) -> bool:
    return await db.fetchval(
        "SELECT EXISTS(SELECT 1 FROM issue_watchers WHERE issue_id = $1 AND user_id = $2)",
        issue_id, user_id,
    )


# ---------------------------------------------------------------------------
# Worklogs
# ---------------------------------------------------------------------------

async def _recalculate_time_logged(db: asyncpg.Connection, issue_id: UUID) -> None:
    """Recompute issues.time_logged from the sum of all worklog durations."""
    await db.execute(
        """
        UPDATE issues SET time_logged = (
            SELECT make_interval(secs := COALESCE(SUM(duration_seconds), 0))
            FROM worklogs WHERE issue_id = $1
        ) WHERE id = $1
        """,
        issue_id,
    )


async def list_worklogs(
    db: asyncpg.Connection,
    issue_id: UUID,
) -> list[dict]:
    """Return all worklogs for an issue, newest first."""
    rows = await db.fetch(
        """
        SELECT id, issue_id, user_id, duration_seconds, description, logged_at, created_at
        FROM worklogs
        WHERE issue_id = $1
        ORDER BY logged_at DESC, created_at DESC
        """,
        issue_id,
    )
    return [dict(r) for r in rows]


async def create_worklog(
    db: asyncpg.Connection,
    issue_id: UUID,
    user_id: UUID,
    duration_seconds: int,
    description: str | None,
    logged_at,
) -> dict:
    """Insert a worklog entry and recalculate the issue's time_logged."""
    from datetime import date as _date
    if logged_at is None:
        logged_at = _date.today()

    async with db.transaction():
        row = await db.fetchrow(
            """
            INSERT INTO worklogs (issue_id, user_id, duration_seconds, description, logged_at)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id, issue_id, user_id, duration_seconds, description, logged_at, created_at
            """,
            issue_id,
            user_id,
            duration_seconds,
            description,
            logged_at,
        )
        await _recalculate_time_logged(db, issue_id)

    return dict(row)


async def delete_worklog(
    db: asyncpg.Connection,
    issue_id: UUID,
    worklog_id: UUID,
) -> None:
    """Delete a worklog and recalculate the issue's time_logged."""
    row = await db.fetchrow(
        "SELECT id FROM worklogs WHERE id = $1 AND issue_id = $2",
        worklog_id,
        issue_id,
    )
    if not row:
        raise NotFoundError("Worklog")

    async with db.transaction():
        await db.execute("DELETE FROM worklogs WHERE id = $1", worklog_id)
        await _recalculate_time_logged(db, issue_id)
