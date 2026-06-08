from datetime import date
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    ProjectAccess,
    WorkspaceAccess,
    get_db,
    require_project_access,
    require_project_config,
    require_workspace_member,
)
from app.exceptions import ForbiddenError
from app.projects import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects",
    tags=["projects"],
)


@router.get(
    "",
    response_model=list[schemas.ProjectResponse],
    status_code=status.HTTP_200_OK,
)
async def list_projects(
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.ProjectResponse]:
    projects = await service.list_projects(
        db=db,
        workspace_id=access.workspace_id,
        user_id=access.user_id,
    )
    return [schemas.ProjectResponse(**p) for p in projects]


@router.post(
    "",
    response_model=schemas.ProjectResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_project(
    data: schemas.ProjectCreate,
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ProjectResponse:
    project = await service.create_project(
        db=db,
        workspace_id=access.workspace_id,
        data=data,
        creator_id=access.user_id,
    )
    return schemas.ProjectResponse(**project)


@router.get(
    "/{project_key}",
    response_model=schemas.ProjectResponse,
    status_code=status.HTTP_200_OK,
)
async def get_project(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ProjectResponse:
    # project_id is already resolved by the require_project_access dependency
    row = await db.fetchrow(
        """
        SELECT id, workspace_id, name, key, description, privacy, lead_id,
               start_date, end_date, settings, archived_at, created_at, updated_at
        FROM projects WHERE id = $1
        """,
        access.project_id,
    )
    return schemas.ProjectResponse(**dict(row))


@router.patch(
    "/{project_key}",
    response_model=schemas.ProjectResponse,
    status_code=status.HTTP_200_OK,
)
async def update_project(
    data: schemas.ProjectUpdate,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ProjectResponse:
    if access.project_role not in ("lead",) and access.workspace_role not in ("owner", "admin"):
        raise ForbiddenError("Only project leads or workspace admins can update projects")
    project = await service.update_project(
        db=db,
        project_id=access.project_id,
        data=data,
    )
    return schemas.ProjectResponse(**project)


@router.get(
    "/{project_key}/statuses",
    status_code=status.HTTP_200_OK,
)
async def list_project_statuses(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[dict]:
    """Return all statuses used by this project's boards, ordered by column position."""
    rows = await db.fetch(
        """
        SELECT DISTINCT ON (s.id)
               s.id, s.name, s.color, s.category, bc.position
        FROM board_columns bc
        JOIN statuses s ON s.id = bc.status_id
        JOIN boards b ON b.id = bc.board_id
        WHERE b.project_id = $1
        ORDER BY s.id, bc.position
        """,
        access.project_id,
    )
    return sorted([dict(r) for r in rows], key=lambda r: r["position"])


@router.get(
    "/{project_key}/issue-types",
    response_model=list[schemas.IssueTypeResponse],
    status_code=status.HTTP_200_OK,
)
async def list_issue_types(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.IssueTypeResponse]:
    """List all issue types for the project, ordered by position."""
    rows = await service.list_issue_types(db=db, project_id=access.project_id)
    return [schemas.IssueTypeResponse(**r) for r in rows]


@router.post(
    "/{project_key}/issue-types",
    response_model=schemas.IssueTypeResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_issue_type(
    data: schemas.IssueTypeCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.IssueTypeResponse:
    """Create a new issue type for the project."""
    row = await service.create_issue_type(db=db, project_id=access.project_id, data=data)
    return schemas.IssueTypeResponse(**row)


@router.patch(
    "/{project_key}/issue-types/{type_id}",
    response_model=schemas.IssueTypeResponse,
    status_code=status.HTTP_200_OK,
)
async def update_issue_type(
    type_id: UUID,
    data: schemas.IssueTypeUpdate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.IssueTypeResponse:
    """Update name, icon, color, or position of an issue type."""
    row = await service.update_issue_type(
        db=db,
        type_id=type_id,
        project_id=access.project_id,
        data=data,
    )
    return schemas.IssueTypeResponse(**row)


@router.delete(
    "/{project_key}/issue-types/{type_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_issue_type(
    type_id: UUID,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Delete an issue type from the project."""
    await service.delete_issue_type(
        db=db,
        type_id=type_id,
        project_id=access.project_id,
    )


@router.post(
    "/{project_key}/archive",
    response_model=schemas.ProjectResponse,
    status_code=status.HTTP_200_OK,
)
async def archive_project(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ProjectResponse:
    if access.project_role not in ("lead",) and access.workspace_role not in ("owner", "admin"):
        raise ForbiddenError("Only project leads or workspace admins can archive projects")
    project = await service.archive_project(db=db, project_id=access.project_id)
    return schemas.ProjectResponse(**project)


# ---------------------------------------------------------------------------
# Calendar endpoint
# ---------------------------------------------------------------------------

@router.get(
    "/{project_key}/calendar",
    response_model=schemas.CalendarResponse,
    status_code=status.HTTP_200_OK,
)
async def get_calendar(
    start: date = Query(..., description="Start of the calendar range (inclusive)"),
    end: date = Query(..., description="End of the calendar range (inclusive)"),
    q: str | None = Query(None, description="Filter issues by title (case-insensitive)"),
    priority: list[str] | None = Query(None, description="Filter issues by priority"),
    assignee_id: UUID | None = Query(None, description="Filter issues by assignee"),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.CalendarResponse:
    """Return issues, releases, milestones, and sprints for the given date range."""
    data = await service.get_calendar(
        db=db,
        project_id=access.project_id,
        start_date=start,
        end_date=end,
        q=q,
        priority=priority,
        assignee_id=assignee_id,
    )
    return schemas.CalendarResponse(
        issues=[schemas.CalendarIssue(**i) for i in data["issues"]],
        releases=[schemas.CalendarRelease(**r) for r in data["releases"]],
        milestones=[schemas.CalendarMilestone(**m) for m in data["milestones"]],
        sprints=[schemas.CalendarSprint(**s) for s in data["sprints"]],
    )


# ---------------------------------------------------------------------------
# Custom field definition endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/{project_key}/custom-fields",
    response_model=list[schemas.CustomFieldResponse],
    status_code=status.HTTP_200_OK,
)
async def list_custom_fields(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.CustomFieldResponse]:
    """List all custom field definitions for the project, ordered by position."""
    rows = await service.list_custom_fields(db=db, project_id=access.project_id)
    return [schemas.CustomFieldResponse(**r) for r in rows]


@router.post(
    "/{project_key}/custom-fields",
    response_model=schemas.CustomFieldResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_custom_field(
    data: schemas.CustomFieldCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.CustomFieldResponse:
    """Create a new custom field definition for the project."""
    row = await service.create_custom_field(db=db, project_id=access.project_id, data=data)
    return schemas.CustomFieldResponse(**row)


@router.patch(
    "/{project_key}/custom-fields/{field_id}",
    response_model=schemas.CustomFieldResponse,
    status_code=status.HTTP_200_OK,
)
async def update_custom_field(
    field_id: UUID,
    data: schemas.CustomFieldUpdate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.CustomFieldResponse:
    """Update name, config, or position of a custom field definition."""
    row = await service.update_custom_field(
        db=db,
        field_id=field_id,
        project_id=access.project_id,
        data=data,
    )
    return schemas.CustomFieldResponse(**row)


@router.delete(
    "/{project_key}/custom-fields/{field_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_custom_field(
    field_id: UUID,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Delete a custom field definition from the project."""
    await service.delete_custom_field(
        db=db,
        field_id=field_id,
        project_id=access.project_id,
    )


# ---------------------------------------------------------------------------
# Workflow status endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/{project_key}/workflow/statuses",
    response_model=list[schemas.StatusResponse],
    status_code=status.HTTP_200_OK,
)
async def list_workflow_statuses(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.StatusResponse]:
    """List all statuses in the project's default workflow, ordered by position."""
    rows = await service.list_statuses(db=db, project_id=access.project_id)
    return [schemas.StatusResponse(**r) for r in rows]


@router.post(
    "/{project_key}/workflow/statuses",
    response_model=schemas.StatusResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_workflow_status(
    data: schemas.StatusCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.StatusResponse:
    """Create a new status in the project's default workflow."""
    row = await service.create_status(db=db, project_id=access.project_id, data=data)
    return schemas.StatusResponse(**row)


@router.patch(
    "/{project_key}/workflow/statuses/{status_id}",
    response_model=schemas.StatusResponse,
    status_code=status.HTTP_200_OK,
)
async def update_workflow_status(
    status_id: UUID,
    data: schemas.StatusUpdate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.StatusResponse:
    """Update name, color, category, or position of a status."""
    row = await service.update_status(
        db=db,
        project_id=access.project_id,
        status_id=status_id,
        data=data,
    )
    return schemas.StatusResponse(**row)


@router.delete(
    "/{project_key}/workflow/statuses/{status_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_workflow_status(
    status_id: UUID,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Delete a status (must not be in use by any issues)."""
    await service.delete_status(
        db=db,
        project_id=access.project_id,
        status_id=status_id,
    )


# ---------------------------------------------------------------------------
# Workflow transition endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/{project_key}/workflow/transitions",
    response_model=list[schemas.TransitionResponse],
    status_code=status.HTTP_200_OK,
)
async def list_workflow_transitions(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.TransitionResponse]:
    """List all transitions in the project's default workflow."""
    rows = await service.list_transitions(db=db, project_id=access.project_id)
    return [schemas.TransitionResponse(**r) for r in rows]


@router.post(
    "/{project_key}/workflow/transitions",
    response_model=schemas.TransitionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_workflow_transition(
    data: schemas.TransitionCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.TransitionResponse:
    """Add a transition (from_status_id nullable means 'from any status')."""
    row = await service.create_transition(db=db, project_id=access.project_id, data=data)
    return schemas.TransitionResponse(**row)


@router.delete(
    "/{project_key}/workflow/transitions/{transition_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_workflow_transition(
    transition_id: UUID,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Remove a transition from the project's default workflow."""
    await service.delete_transition(
        db=db,
        project_id=access.project_id,
        transition_id=transition_id,
    )
