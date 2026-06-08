from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_write,
)
from app.sprints import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/sprints",
    tags=["sprints"],
)


@router.get(
    "",
    response_model=list[schemas.SprintResponse],
    status_code=status.HTTP_200_OK,
)
async def list_sprints(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
    status_filter: str | None = Query(None, alias="status"),
) -> list[schemas.SprintResponse]:
    sprints = await service.list_sprints(
        db=db,
        project_id=access.project_id,
        status_filter=status_filter,
    )
    return [schemas.SprintResponse(**s) for s in sprints]


@router.post(
    "",
    response_model=schemas.SprintResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_sprint(
    data: schemas.SprintCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.SprintResponse:
    sprint = await service.create_sprint(
        db=db,
        project_id=access.project_id,
        data=data,
    )
    return schemas.SprintResponse(**sprint)


@router.get(
    "/{sprint_id}",
    status_code=status.HTTP_200_OK,
)
async def get_sprint(
    sprint_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    sprints = await service.list_sprints(db=db, project_id=access.project_id)
    sprint = next((s for s in sprints if s["id"] == sprint_id), None)
    if not sprint:
        from app.exceptions import NotFoundError
        raise NotFoundError("Sprint")
    sprint["issues"] = await service.get_sprint_issues(db=db, sprint_id=sprint_id)
    return sprint


@router.patch(
    "/{sprint_id}",
    response_model=schemas.SprintResponse,
    status_code=status.HTTP_200_OK,
)
async def update_sprint(
    sprint_id: UUID,
    data: schemas.SprintUpdate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.SprintResponse:
    sprint = await service.update_sprint(
        db=db,
        sprint_id=sprint_id,
        project_id=access.project_id,
        data=data,
    )
    return schemas.SprintResponse(**sprint)


@router.delete(
    "/{sprint_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_sprint(
    sprint_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.delete_sprint(db=db, sprint_id=sprint_id, project_id=access.project_id)


@router.post(
    "/{sprint_id}/start",
    response_model=schemas.SprintResponse,
    status_code=status.HTTP_200_OK,
)
async def start_sprint(
    sprint_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.SprintResponse:
    sprint = await service.start_sprint(
        db=db,
        sprint_id=sprint_id,
        project_id=access.project_id,
    )
    return schemas.SprintResponse(**sprint)


@router.post(
    "/{sprint_id}/complete",
    response_model=schemas.SprintResponse,
    status_code=status.HTTP_200_OK,
)
async def complete_sprint(
    sprint_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.SprintResponse:
    sprint = await service.complete_sprint(
        db=db,
        sprint_id=sprint_id,
        project_id=access.project_id,
    )
    return schemas.SprintResponse(**sprint)


@router.post(
    "/{sprint_id}/issues",
    status_code=status.HTTP_200_OK,
)
async def add_issues_to_sprint(
    sprint_id: UUID,
    data: schemas.SprintIssueAdd,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    added = await service.add_issues_to_sprint(
        db=db,
        sprint_id=sprint_id,
        issue_keys=data.issue_ids,
        project_id=access.project_id,
    )
    return {"added": added}


@router.delete(
    "/{sprint_id}/issues/{issue_key}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_issue_from_sprint(
    sprint_id: UUID,
    issue_key: str,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.remove_issue_from_sprint(
        db=db,
        sprint_id=sprint_id,
        issue_key=issue_key,
        project_id=access.project_id,
    )
