from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    WorkspaceAccess,
    get_db,
    require_workspace_admin,
    require_workspace_member,
)
from app.labels import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/labels",
    tags=["labels"],
)


@router.get(
    "",
    response_model=list[schemas.LabelResponse],
    status_code=status.HTTP_200_OK,
)
async def list_labels(
    project_id: UUID | None = Query(None),
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.LabelResponse]:
    labels = await service.list_labels(
        db=db,
        workspace_id=access.workspace_id,
        project_id=project_id,
    )
    return [schemas.LabelResponse(**label) for label in labels]


@router.post(
    "",
    response_model=schemas.LabelResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_label(
    data: schemas.LabelCreate,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.LabelResponse:
    label = await service.create_label(
        db=db,
        workspace_id=access.workspace_id,
        data=data,
    )
    return schemas.LabelResponse(**label)


@router.patch(
    "/{label_id}",
    response_model=schemas.LabelResponse,
    status_code=status.HTTP_200_OK,
)
async def update_label(
    label_id: UUID,
    data: schemas.LabelUpdate,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.LabelResponse:
    label = await service.update_label(
        db=db,
        label_id=label_id,
        workspace_id=access.workspace_id,
        data=data,
    )
    return schemas.LabelResponse(**label)


@router.delete(
    "/{label_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_label(
    label_id: UUID,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.delete_label(
        db=db,
        label_id=label_id,
        workspace_id=access.workspace_id,
    )
