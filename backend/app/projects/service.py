from datetime import date
from uuid import UUID

import asyncpg

from app.exceptions import ConflictError, NotFoundError, ValidationError
from app.projects.schemas import (
    CustomFieldCreate,
    CustomFieldUpdate,
    IssueTypeCreate,
    IssueTypeUpdate,
    ProjectCreate,
    ProjectUpdate,
    StatusCreate,
    StatusUpdate,
    TransitionCreate,
)


async def create_project(
    db: asyncpg.Connection,
    workspace_id: UUID,
    data: ProjectCreate,
    creator_id: UUID,
) -> dict:
    """Create a new project and add the creator as the project lead."""
    existing = await db.fetchrow(
        "SELECT id FROM projects WHERE workspace_id = $1 AND key = $2",
        workspace_id,
        data.key,
    )
    if existing:
        raise ConflictError(f"Project key '{data.key}' already exists in this workspace")

    async with db.transaction():
        project = await db.fetchrow(
            """
            INSERT INTO projects (workspace_id, name, key, description, privacy, lead_id)
            VALUES ($1, $2, $3, $4, $5, $6)
            RETURNING id, workspace_id, name, key, description, privacy, lead_id,
                      archived_at, created_at, updated_at
            """,
            workspace_id,
            data.name,
            data.key,
            data.description,
            data.privacy,
            creator_id,
        )
        # Add creator as lead project member
        await db.execute(
            """
            INSERT INTO project_members (project_id, user_id, role)
            VALUES ($1, $2, 'lead')
            ON CONFLICT (project_id, user_id) DO UPDATE SET role = 'lead'
            """,
            project["id"],
            creator_id,
        )

    return dict(project)


async def list_projects(
    db: asyncpg.Connection,
    workspace_id: UUID,
    user_id: UUID,
) -> list[dict]:
    """Return projects accessible to the user (all public + private ones they're member of)."""
    rows = await db.fetch(
        """
        SELECT DISTINCT p.id, p.workspace_id, p.name, p.key, p.description,
               p.privacy, p.lead_id, p.start_date, p.end_date, p.settings, p.archived_at, p.created_at, p.updated_at
        FROM projects p
        LEFT JOIN project_members pm ON pm.project_id = p.id AND pm.user_id = $2
        JOIN workspace_members wm ON wm.workspace_id = p.workspace_id AND wm.user_id = $2
        WHERE p.workspace_id = $1
          AND p.archived_at IS NULL
          AND (
              p.privacy = 'public'
              OR pm.user_id IS NOT NULL
              OR wm.role IN ('owner', 'admin')
          )
        ORDER BY p.name
        """,
        workspace_id,
        user_id,
    )
    return [dict(r) for r in rows]


async def get_project(
    db: asyncpg.Connection,
    workspace_id: UUID,
    key: str,
) -> dict:
    """Fetch a single project by workspace_id and project key."""
    row = await db.fetchrow(
        """
        SELECT id, workspace_id, name, key, description, privacy, lead_id, start_date, end_date, settings,
               archived_at, created_at, updated_at
        FROM projects
        WHERE workspace_id = $1 AND key = $2
        """,
        workspace_id,
        key,
    )
    if not row:
        raise NotFoundError("Project")
    return dict(row)


async def update_project(
    db: asyncpg.Connection,
    project_id: UUID,
    data: ProjectUpdate,
) -> dict:
    """Partially update a project's mutable fields."""
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.description is not None:
        fields.append(f"description = ${idx}")
        values.append(data.description)
        idx += 1
    if data.privacy is not None:
        fields.append(f"privacy = ${idx}")
        values.append(data.privacy)
        idx += 1
    if data.lead_id is not None:
        fields.append(f"lead_id = ${idx}")
        values.append(data.lead_id)
        idx += 1
    if "start_date" in data.model_fields_set:
        fields.append(f"start_date = ${idx}")
        values.append(data.start_date)
        idx += 1
    if "end_date" in data.model_fields_set:
        fields.append(f"end_date = ${idx}")
        values.append(data.end_date)
        idx += 1
    if data.settings is not None:
        import json as _json
        fields.append(f"settings = ${idx}::jsonb")
        values.append(_json.dumps(data.settings))
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """
            SELECT id, workspace_id, name, key, description, privacy, lead_id, settings,
                   archived_at, created_at, updated_at
            FROM projects WHERE id = $1
            """,
            project_id,
        )
        return dict(row)

    fields.append("updated_at = now()")
    values.append(project_id)
    query = f"""
        UPDATE projects
        SET {", ".join(fields)}
        WHERE id = ${idx}
        RETURNING id, workspace_id, name, key, description, privacy, lead_id, settings,
                  archived_at, created_at, updated_at
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Project")
    return dict(row)


async def archive_project(
    db: asyncpg.Connection,
    project_id: UUID,
) -> dict:
    """Set archived_at on a project."""
    row = await db.fetchrow(
        """
        UPDATE projects
        SET archived_at = now(), updated_at = now()
        WHERE id = $1
        RETURNING id, workspace_id, name, key, description, privacy, lead_id, settings,
                  archived_at, created_at, updated_at
        """,
        project_id,
    )
    if not row:
        raise NotFoundError("Project")
    return dict(row)


# ---------------------------------------------------------------------------
# Issue type service functions
# ---------------------------------------------------------------------------

async def list_issue_types(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    """Return all issue types for a project ordered by position."""
    rows = await db.fetch(
        """
        SELECT id, project_id, name, icon, color, is_subtask, is_default, position, created_at
        FROM issue_types
        WHERE project_id = $1
        ORDER BY position, name
        """,
        project_id,
    )
    return [dict(r) for r in rows]


async def create_issue_type(
    db: asyncpg.Connection,
    project_id: UUID,
    data: IssueTypeCreate,
) -> dict:
    """Insert a new issue type for the project."""
    row = await db.fetchrow(
        """
        INSERT INTO issue_types (project_id, name, icon, color, is_subtask, is_default, position)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        RETURNING id, project_id, name, icon, color, is_subtask, is_default, position, created_at
        """,
        project_id,
        data.name,
        data.icon,
        data.color,
        data.is_subtask,
        data.is_default,
        data.position,
    )
    return dict(row)


async def update_issue_type(
    db: asyncpg.Connection,
    type_id: UUID,
    project_id: UUID,
    data: IssueTypeUpdate,
) -> dict:
    """Partially update an issue type's mutable fields."""
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.icon is not None:
        fields.append(f"icon = ${idx}")
        values.append(data.icon)
        idx += 1
    if data.color is not None:
        fields.append(f"color = ${idx}")
        values.append(data.color)
        idx += 1
    if data.position is not None:
        fields.append(f"position = ${idx}")
        values.append(data.position)
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """
            SELECT id, project_id, name, icon, color, is_subtask, is_default, position, created_at
            FROM issue_types
            WHERE id = $1 AND project_id = $2
            """,
            type_id,
            project_id,
        )
        if not row:
            raise NotFoundError("Issue type")
        return dict(row)

    values.extend([type_id, project_id])
    query = f"""
        UPDATE issue_types
        SET {", ".join(fields)}
        WHERE id = ${idx} AND project_id = ${idx + 1}
        RETURNING id, project_id, name, icon, color, is_subtask, is_default, position, created_at
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Issue type")
    return dict(row)


async def delete_issue_type(
    db: asyncpg.Connection,
    type_id: UUID,
    project_id: UUID,
) -> None:
    """Delete an issue type, verifying it belongs to the given project."""
    result = await db.execute(
        "DELETE FROM issue_types WHERE id = $1 AND project_id = $2",
        type_id,
        project_id,
    )
    # asyncpg returns "DELETE N" where N is the number of rows deleted
    if result == "DELETE 0":
        raise NotFoundError("Issue type")


# ---------------------------------------------------------------------------
# Custom field definition service functions
# ---------------------------------------------------------------------------

async def list_custom_fields(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    """Return all custom field definitions for a project ordered by position."""
    rows = await db.fetch(
        """
        SELECT id, project_id, name, field_type, config, position
        FROM custom_field_definitions
        WHERE project_id = $1
        ORDER BY position, name
        """,
        project_id,
    )
    return [dict(r) for r in rows]


async def create_custom_field(
    db: asyncpg.Connection,
    project_id: UUID,
    data: CustomFieldCreate,
) -> dict:
    """Insert a new custom field definition for the project."""
    import json as _json
    config_val = _json.dumps(data.config) if data.config is not None else None
    row = await db.fetchrow(
        """
        INSERT INTO custom_field_definitions (project_id, name, field_type, config, position)
        VALUES ($1, $2, $3, $4::jsonb, $5)
        RETURNING id, project_id, name, field_type, config, position
        """,
        project_id,
        data.name,
        data.field_type,
        config_val,
        data.position,
    )
    return dict(row)


async def update_custom_field(
    db: asyncpg.Connection,
    field_id: UUID,
    project_id: UUID,
    data: CustomFieldUpdate,
) -> dict:
    """Partially update a custom field definition."""
    import json as _json
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.config is not None:
        fields.append(f"config = ${idx}::jsonb")
        values.append(_json.dumps(data.config))
        idx += 1
    if data.position is not None:
        fields.append(f"position = ${idx}")
        values.append(data.position)
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """
            SELECT id, project_id, name, field_type, config, position
            FROM custom_field_definitions
            WHERE id = $1 AND project_id = $2
            """,
            field_id,
            project_id,
        )
        if not row:
            raise NotFoundError("Custom field")
        return dict(row)

    values.extend([field_id, project_id])
    query = f"""
        UPDATE custom_field_definitions
        SET {", ".join(fields)}
        WHERE id = ${idx} AND project_id = ${idx + 1}
        RETURNING id, project_id, name, field_type, config, position
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Custom field")
    return dict(row)


async def delete_custom_field(
    db: asyncpg.Connection,
    field_id: UUID,
    project_id: UUID,
) -> None:
    """Delete a custom field definition, verifying it belongs to the given project."""
    result = await db.execute(
        "DELETE FROM custom_field_definitions WHERE id = $1 AND project_id = $2",
        field_id,
        project_id,
    )
    if result == "DELETE 0":
        raise NotFoundError("Custom field")


# ---------------------------------------------------------------------------
# Workflow / status / transition service functions
# ---------------------------------------------------------------------------

async def _get_default_workflow_id(db: asyncpg.Connection, project_id: UUID) -> UUID:
    """Return the id of the project's default workflow, or raise NotFoundError."""
    row = await db.fetchrow(
        "SELECT id FROM workflows WHERE project_id = $1 AND is_default = true",
        project_id,
    )
    if not row:
        raise NotFoundError("Default workflow")
    return row["id"]


async def list_statuses(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    """Return all statuses in the project's default workflow ordered by position."""
    workflow_id = await _get_default_workflow_id(db, project_id)
    rows = await db.fetch(
        """
        SELECT id, workflow_id, name, color, category, position
        FROM statuses
        WHERE workflow_id = $1
        ORDER BY position, name
        """,
        workflow_id,
    )
    return [dict(r) for r in rows]


async def create_status(
    db: asyncpg.Connection,
    project_id: UUID,
    data: StatusCreate,
) -> dict:
    """Insert a new status into the project's default workflow."""
    workflow_id = await _get_default_workflow_id(db, project_id)
    row = await db.fetchrow(
        """
        INSERT INTO statuses (workflow_id, name, color, category, position)
        VALUES ($1, $2, $3, $4, $5)
        RETURNING id, workflow_id, name, color, category, position
        """,
        workflow_id,
        data.name,
        data.color,
        data.category,
        data.position,
    )
    return dict(row)


async def update_status(
    db: asyncpg.Connection,
    project_id: UUID,
    status_id: UUID,
    data: StatusUpdate,
) -> dict:
    """Partially update a status that belongs to the project's default workflow."""
    workflow_id = await _get_default_workflow_id(db, project_id)

    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.color is not None:
        fields.append(f"color = ${idx}")
        values.append(data.color)
        idx += 1
    if data.category is not None:
        fields.append(f"category = ${idx}")
        values.append(data.category)
        idx += 1
    if data.position is not None:
        fields.append(f"position = ${idx}")
        values.append(data.position)
        idx += 1

    if not fields:
        row = await db.fetchrow(
            """
            SELECT id, workflow_id, name, color, category, position
            FROM statuses WHERE id = $1 AND workflow_id = $2
            """,
            status_id,
            workflow_id,
        )
        if not row:
            raise NotFoundError("Status")
        return dict(row)

    values.extend([status_id, workflow_id])
    query = f"""
        UPDATE statuses
        SET {", ".join(fields)}
        WHERE id = ${idx} AND workflow_id = ${idx + 1}
        RETURNING id, workflow_id, name, color, category, position
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Status")
    return dict(row)


async def delete_status(
    db: asyncpg.Connection,
    project_id: UUID,
    status_id: UUID,
) -> None:
    """Delete a status, ensuring it is not currently referenced by any issues."""
    workflow_id = await _get_default_workflow_id(db, project_id)

    # Verify the status belongs to this workflow
    row = await db.fetchrow(
        "SELECT id FROM statuses WHERE id = $1 AND workflow_id = $2",
        status_id,
        workflow_id,
    )
    if not row:
        raise NotFoundError("Status")

    # Reject if any issues currently use this status
    in_use = await db.fetchval(
        "SELECT EXISTS(SELECT 1 FROM issues WHERE status_id = $1 AND archived_at IS NULL)",
        status_id,
    )
    if in_use:
        raise ValidationError("Cannot delete a status that is in use by issues")

    await db.execute("DELETE FROM statuses WHERE id = $1", status_id)


async def list_transitions(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    """Return all transitions for the project's default workflow."""
    workflow_id = await _get_default_workflow_id(db, project_id)
    rows = await db.fetch(
        """
        SELECT id, workflow_id, from_status_id, to_status_id
        FROM workflow_transitions
        WHERE workflow_id = $1
        ORDER BY from_status_id NULLS FIRST, to_status_id
        """,
        workflow_id,
    )
    return [dict(r) for r in rows]


async def create_transition(
    db: asyncpg.Connection,
    project_id: UUID,
    data: TransitionCreate,
) -> dict:
    """Add a transition to the project's default workflow."""
    workflow_id = await _get_default_workflow_id(db, project_id)
    row = await db.fetchrow(
        """
        INSERT INTO workflow_transitions (workflow_id, from_status_id, to_status_id)
        VALUES ($1, $2, $3)
        RETURNING id, workflow_id, from_status_id, to_status_id
        """,
        workflow_id,
        data.from_status_id,
        data.to_status_id,
    )
    return dict(row)


async def delete_transition(
    db: asyncpg.Connection,
    project_id: UUID,
    transition_id: UUID,
) -> None:
    """Remove a transition that belongs to the project's default workflow."""
    workflow_id = await _get_default_workflow_id(db, project_id)
    result = await db.execute(
        "DELETE FROM workflow_transitions WHERE id = $1 AND workflow_id = $2",
        transition_id,
        workflow_id,
    )
    if result == "DELETE 0":
        raise NotFoundError("Transition")


# ---------------------------------------------------------------------------
# Calendar service function
# ---------------------------------------------------------------------------

async def get_calendar(
    db: asyncpg.Connection,
    project_id: UUID,
    start_date: date,
    end_date: date,
    q: str | None,
    priority: list[str] | None,
    assignee_id: UUID | None,
) -> dict:
    """Return issues, releases, milestones, and sprints for the calendar range."""

    # --- Issues ---
    # Build the query dynamically to support optional filters.
    issue_conditions = [
        "i.project_id = $1",
        "i.due_date >= $2",
        "i.due_date <= $3",
        "i.archived_at IS NULL",
    ]
    issue_values: list = [project_id, start_date, end_date]
    idx = 4

    if q:
        issue_conditions.append(f"i.title ILIKE ${idx}")
        issue_values.append(f"%{q}%")
        idx += 1

    if priority:
        issue_conditions.append(f"i.priority = ANY(${idx}::issue_priority[])")
        issue_values.append(priority)
        idx += 1

    if assignee_id:
        issue_conditions.append(
            f"EXISTS (SELECT 1 FROM issue_assignees ia2 WHERE ia2.issue_id = i.id AND ia2.user_id = ${idx})"
        )
        issue_values.append(assignee_id)
        idx += 1

    issue_where = " AND ".join(issue_conditions)
    issue_query = f"""
        SELECT
            i.id,
            i.key,
            i.title,
            i.due_date,
            i.priority::text,
            s.name  AS status_name,
            s.color AS status_color,
            it.name AS issue_type_name,
            (
                SELECT u.email
                FROM issue_assignees ia
                JOIN auth.users u ON u.id = ia.user_id
                WHERE ia.issue_id = i.id
                ORDER BY ia.is_primary DESC, ia.assigned_at
                LIMIT 1
            ) AS assignee_email
        FROM issues i
        LEFT JOIN statuses     s  ON s.id  = i.status_id
        LEFT JOIN issue_types  it ON it.id = i.issue_type_id
        WHERE {issue_where}
        ORDER BY i.due_date, i.key
    """
    issue_rows = await db.fetch(issue_query, *issue_values)
    issues = [dict(r) for r in issue_rows]

    # --- Releases ---
    release_rows = await db.fetch(
        """
        SELECT id, name, release_date, status::text
        FROM releases
        WHERE project_id = $1
          AND release_date >= $2
          AND release_date <= $3
        ORDER BY release_date NULLS LAST, name
        """,
        project_id,
        start_date,
        end_date,
    )
    releases = [dict(r) for r in release_rows]

    # --- Milestones ---
    milestone_rows = await db.fetch(
        """
        SELECT id, name, due_date
        FROM milestones
        WHERE project_id = $1
          AND due_date >= $2
          AND due_date <= $3
        ORDER BY due_date NULLS LAST, name
        """,
        project_id,
        start_date,
        end_date,
    )
    milestones = [dict(r) for r in milestone_rows]

    # --- Sprints (overlapping the range) ---
    sprint_rows = await db.fetch(
        """
        SELECT id, name, start_date, end_date, status::text
        FROM sprints
        WHERE project_id = $1
          AND start_date <= $3
          AND end_date   >= $2
        ORDER BY start_date NULLS LAST, name
        """,
        project_id,
        start_date,
        end_date,
    )
    sprints = [dict(r) for r in sprint_rows]

    return {
        "issues": issues,
        "releases": releases,
        "milestones": milestones,
        "sprints": sprints,
    }
