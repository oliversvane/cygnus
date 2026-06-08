from datetime import date
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
)
from app.reports import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/reports",
    tags=["reports"],
)


@router.get(
    "/burndown",
    response_model=list[schemas.BurndownPoint],
    status_code=status.HTTP_200_OK,
)
async def get_burndown(
    sprint_id: UUID = Query(...),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.BurndownPoint]:
    points = await service.get_burndown(db=db, sprint_id=sprint_id)
    return [schemas.BurndownPoint(**p) for p in points]


@router.get(
    "/velocity",
    response_model=list[schemas.VelocityItem],
    status_code=status.HTTP_200_OK,
)
async def get_velocity(
    n: int = Query(10, ge=1, le=50),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.VelocityItem]:
    items = await service.get_velocity(
        db=db,
        project_id=access.project_id,
        last_n_sprints=n,
    )
    return [schemas.VelocityItem(**i) for i in items]


@router.get(
    "/cumulative-flow",
    response_model=list[schemas.CfdPoint],
    status_code=status.HTTP_200_OK,
)
async def get_cumulative_flow(
    start: date = Query(...),
    end: date = Query(...),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.CfdPoint]:
    points = await service.get_cumulative_flow(
        db=db,
        project_id=access.project_id,
        start_date=start,
        end_date=end,
    )
    return [schemas.CfdPoint(**p) for p in points]


@router.get(
    "/cycle-time",
    response_model=list[schemas.CycleTimeItem],
    status_code=status.HTTP_200_OK,
)
async def get_cycle_time(
    start: date = Query(...),
    end: date = Query(...),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.CycleTimeItem]:
    items = await service.get_cycle_time(
        db=db,
        project_id=access.project_id,
        start_date=start,
        end_date=end,
    )
    return [schemas.CycleTimeItem(**i) for i in items]


@router.get(
    "/workload",
    response_model=list[schemas.WorkloadItem],
    status_code=status.HTTP_200_OK,
)
async def get_workload(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.WorkloadItem]:
    items = await service.get_workload(db=db, project_id=access.project_id)
    return [schemas.WorkloadItem(**i) for i in items]
