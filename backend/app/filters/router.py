from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    WorkspaceAccess,
    get_db,
    require_workspace_member,
)
from app.filters import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/filters",
    tags=["filters"],
)


@router.get(
    "",
    response_model=list[schemas.SavedFilterResponse],
    status_code=status.HTTP_200_OK,
)
async def list_filters(
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
    project_id: UUID | None = Query(None),
) -> list[schemas.SavedFilterResponse]:
    filters = await service.list_saved_filters(
        db=db,
        workspace_id=access.workspace_id,
        project_id=project_id,
        user_id=access.user_id,
    )
    return [schemas.SavedFilterResponse(**f) for f in filters]


@router.post(
    "",
    response_model=schemas.SavedFilterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_filter(
    data: schemas.SavedFilterCreate,
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.SavedFilterResponse:
    saved = await service.create_filter(
        db=db,
        workspace_id=access.workspace_id,
        data=data,
        owner_id=access.user_id,
    )
    return schemas.SavedFilterResponse(**saved)


@router.patch(
    "/{filter_id}",
    response_model=schemas.SavedFilterResponse,
    status_code=status.HTTP_200_OK,
)
async def update_filter(
    filter_id: UUID,
    data: schemas.SavedFilterUpdate,
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.SavedFilterResponse:
    saved = await service.update_filter(
        db=db,
        filter_id=filter_id,
        workspace_id=access.workspace_id,
        data=data,
        user_id=access.user_id,
    )
    return schemas.SavedFilterResponse(**saved)


@router.delete(
    "/{filter_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_filter(
    filter_id: UUID,
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.delete_filter(
        db=db,
        filter_id=filter_id,
        workspace_id=access.workspace_id,
        user_id=access.user_id,
    )
