from datetime import date
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
)
from app.exceptions import ForbiddenError, NotFoundError
from app.issues.service import _recalculate_time_logged
from app.timesheets import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/timesheets",
    tags=["timesheets"],
)


def _is_admin(access: ProjectAccess) -> bool:
    return access.workspace_role in ("owner", "admin") or access.project_role == "lead"


@router.get(
    "",
    response_model=schemas.TimesheetListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_timesheet_entries(
    start: date = Query(...),
    end: date = Query(...),
    user_id: UUID | None = Query(None),
    q: str | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=1000),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.TimesheetListResponse:
    """List all timesheet entries for a project within a date range."""
    items, total = await service.list_timesheet_entries(
        db=db,
        project_id=access.project_id,
        start_date=start,
        end_date=end,
        user_id=user_id,
        q=q,
        page=page,
        page_size=page_size,
        current_user_id=access.user_id,
        is_admin=_is_admin(access),
    )
    return schemas.TimesheetListResponse(
        items=[schemas.TimesheetEntry(**item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/summary",
    response_model=schemas.TimesheetSummaryResponse,
    status_code=status.HTTP_200_OK,
)
async def get_timesheet_summary(
    start: date = Query(...),
    end: date = Query(...),
    user_id: UUID | None = Query(None),
    q: str | None = Query(None),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.TimesheetSummaryResponse:
    """Return aggregate timesheet rollups for a project within a date range."""
    summary = await service.get_timesheet_summary(
        db=db,
        project_id=access.project_id,
        start_date=start,
        end_date=end,
        user_id=user_id,
        q=q,
    )
    return schemas.TimesheetSummaryResponse(**summary)


@router.delete(
    "/{worklog_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_timesheet_entry(
    worklog_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Delete a worklog entry if the caller owns it or has sufficient role."""
    row = await db.fetchrow(
        """
        SELECT w.id, w.user_id, w.issue_id
        FROM worklogs w
        JOIN issues i ON i.id = w.issue_id
        WHERE w.id = $1 AND i.project_id = $2
        """,
        worklog_id,
        access.project_id,
    )
    if not row:
        raise NotFoundError("Worklog")

    is_owner = row["user_id"] == access.user_id
    if not (is_owner or _is_admin(access)):
        raise ForbiddenError("You do not have permission to delete this worklog")

    issue_id = row["issue_id"]
    async with db.transaction():
        await db.execute("DELETE FROM worklogs WHERE id = $1", worklog_id)
        await _recalculate_time_logged(db, issue_id)
