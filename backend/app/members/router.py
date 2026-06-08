from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, status

from app.dependencies import (
    WorkspaceAccess,
    get_db,
    require_workspace_admin,
    require_workspace_member,
)
from app.members import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/members",
    tags=["members"],
)


@router.get(
    "",
    response_model=list[schemas.MemberResponse],
    status_code=status.HTTP_200_OK,
)
async def list_members(
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.MemberResponse]:
    members = await service.list_workspace_members(db=db, workspace_id=access.workspace_id)
    return [schemas.MemberResponse(**m) for m in members]


@router.patch(
    "/{user_id}",
    response_model=schemas.MemberResponse,
    status_code=status.HTTP_200_OK,
)
async def update_member_role(
    user_id: UUID,
    data: schemas.MemberUpdateRequest,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.MemberResponse:
    member = await service.update_member_role(
        db=db,
        workspace_id=access.workspace_id,
        target_user_id=user_id,
        role=data.role,
        requester_role=access.role,
    )
    return schemas.MemberResponse(**member)


@router.delete(
    "/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_member(
    user_id: UUID,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.remove_member(
        db=db,
        workspace_id=access.workspace_id,
        target_user_id=user_id,
        requester_role=access.role,
    )
