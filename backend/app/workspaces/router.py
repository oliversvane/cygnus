from datetime import date

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    WorkspaceAccess,
    get_current_user,
    get_db,
    require_workspace_admin,
    require_workspace_member,
    require_workspace_owner,
)
from app.middleware.auth import UserContext
from app.workspaces import schemas, service

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


@router.get(
    "",
    response_model=list[schemas.WorkspaceResponse],
    status_code=status.HTTP_200_OK,
)
async def list_workspaces(
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.WorkspaceResponse]:
    workspaces = await service.list_user_workspaces(db=db, user_id=user.id)
    return [schemas.WorkspaceResponse(**w) for w in workspaces]


@router.post(
    "",
    response_model=schemas.WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_workspace(
    data: schemas.WorkspaceCreate,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.WorkspaceResponse:
    workspace = await service.create_workspace(db=db, data=data, owner_id=user.id)
    return schemas.WorkspaceResponse(**workspace)


@router.get(
    "/{workspace_slug}",
    response_model=schemas.WorkspaceResponse,
    status_code=status.HTTP_200_OK,
)
async def get_workspace(
    workspace_slug: str,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.WorkspaceResponse:
    workspace = await service.get_workspace(db=db, slug=workspace_slug, user_id=user.id)
    return schemas.WorkspaceResponse(**workspace)


@router.patch(
    "/{workspace_slug}",
    response_model=schemas.WorkspaceResponse,
    status_code=status.HTTP_200_OK,
)
async def update_workspace(
    data: schemas.WorkspaceUpdate,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.WorkspaceResponse:
    workspace = await service.update_workspace(
        db=db,
        workspace_id=access.workspace_id,
        data=data,
    )
    # Re-fetch to get the role for the response
    full = await service.get_workspace(db=db, slug=workspace["slug"], user_id=access.user_id)
    return schemas.WorkspaceResponse(**full)


@router.delete(
    "/{workspace_slug}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_workspace(
    access: WorkspaceAccess = Depends(require_workspace_owner),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.delete_workspace(db=db, workspace_id=access.workspace_id)


@router.get(
    "/{workspace_slug}/my-work",
    status_code=status.HTTP_200_OK,
)
async def get_my_work(
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> list[dict]:
    """Return all issues assigned to the current user across all projects in the workspace,
    sorted by overdue first, then due_date asc, then created_at desc."""
    rows = await db.fetch(
        """
        SELECT
            i.id,
            i.key,
            i.title,
            i.priority,
            i.due_date,
            i.created_at,
            p.key   AS project_key,
            p.name  AS project_name,
            ws.name AS status_name,
            ws.color AS status_color,
            ws.category AS status_category,
            s.name  AS sprint_name
        FROM issues i
        JOIN projects p ON p.id = i.project_id
        JOIN issue_assignees ia ON ia.issue_id = i.id AND ia.user_id = $2
        LEFT JOIN statuses ws ON ws.id = i.status_id
        LEFT JOIN sprints s ON s.id = i.sprint_id
        WHERE p.workspace_id = $1
          AND i.archived_at IS NULL
        ORDER BY
            CASE WHEN i.due_date < CURRENT_DATE THEN 0 ELSE 1 END,
            i.due_date ASC NULLS LAST,
            i.created_at DESC
        """,
        access.workspace_id,
        access.user_id,
    )
    return [dict(r) for r in rows]


@router.get(
    "/{workspace_slug}/calendar",
    status_code=status.HTTP_200_OK,
)
async def get_workspace_calendar(
    start: date = Query(...),
    end: date = Query(...),
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    """Return calendar data (user's issues with due_date in range + all projects) for workspace."""
    issue_rows = await db.fetch(
        """
        SELECT
            i.id,
            i.key,
            i.title,
            i.due_date,
            i.priority,
            p.key   AS project_key,
            p.name  AS project_name,
            ws.name AS status_name,
            ws.color AS status_color,
            ws.category AS status_category
        FROM issues i
        JOIN projects p ON p.id = i.project_id
        JOIN issue_assignees ia ON ia.issue_id = i.id AND ia.user_id = $2
        LEFT JOIN statuses ws ON ws.id = i.status_id
        WHERE p.workspace_id = $1
          AND i.due_date BETWEEN $3::date AND $4::date
          AND i.archived_at IS NULL
        ORDER BY i.due_date ASC
        """,
        access.workspace_id,
        access.user_id,
        start,
        end,
    )

    project_rows = await db.fetch(
        """
        SELECT id, key, name, start_date, end_date, description
        FROM projects
        WHERE workspace_id = $1
          AND archived_at IS NULL
          AND (
              (start_date IS NOT NULL AND end_date IS NOT NULL AND start_date <= $3::date AND end_date >= $2::date)
              OR start_date IS NULL OR end_date IS NULL
          )
        ORDER BY name
        """,
        access.workspace_id,
        start,
        end,
    )

    return {
        "issues": [dict(r) for r in issue_rows],
        "projects": [dict(r) for r in project_rows],
    }
