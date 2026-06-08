
import asyncpg
from fastapi import APIRouter, Depends, status

from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_write,
)
from app.exceptions import NotFoundError
from app.roadmap import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/roadmap",
    tags=["roadmap"],
)


@router.get(
    "",
    response_model=schemas.RoadmapResponse,
    status_code=status.HTTP_200_OK,
)
async def get_roadmap(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.RoadmapResponse:
    data = await service.get_roadmap(db=db, project_id=access.project_id)
    return schemas.RoadmapResponse(
        epics=[schemas.EpicTimelineItem(**e) for e in data["epics"]],
        releases=[schemas.ReleaseResponse(**r) for r in data["releases"]],
        milestones=[schemas.MilestoneResponse(**m) for m in data["milestones"]],
    )


@router.patch(
    "/epics/{issue_key}/timeline",
    status_code=status.HTTP_200_OK,
)
async def update_epic_timeline(
    issue_key: str,
    data: schemas.EpicTimelineUpdate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    # Resolve the issue id from the key
    row = await db.fetchrow(
        "SELECT id FROM issues WHERE key = $1 AND project_id = $2 AND archived_at IS NULL",
        issue_key,
        access.project_id,
    )
    if not row:
        raise NotFoundError("Issue")
    return await service.update_epic_timeline(db=db, issue_id=row["id"], data=data)


@router.get(
    "/releases",
    response_model=list[schemas.ReleaseResponse],
    status_code=status.HTTP_200_OK,
)
async def list_releases(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.ReleaseResponse]:
    releases = await service.list_releases(db=db, project_id=access.project_id)
    return [schemas.ReleaseResponse(**r) for r in releases]


@router.post(
    "/releases",
    response_model=schemas.ReleaseResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_release(
    data: schemas.ReleaseCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ReleaseResponse:
    release = await service.create_release(
        db=db,
        project_id=access.project_id,
        data=data,
    )
    return schemas.ReleaseResponse(**release)


@router.get(
    "/milestones",
    response_model=list[schemas.MilestoneResponse],
    status_code=status.HTTP_200_OK,
)
async def list_milestones(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.MilestoneResponse]:
    milestones = await service.list_milestones(db=db, project_id=access.project_id)
    return [schemas.MilestoneResponse(**m) for m in milestones]


@router.post(
    "/milestones",
    response_model=schemas.MilestoneResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_milestone(
    data: schemas.MilestoneCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.MilestoneResponse:
    milestone = await service.create_milestone(
        db=db,
        project_id=access.project_id,
        data=data,
    )
    return schemas.MilestoneResponse(**milestone)
