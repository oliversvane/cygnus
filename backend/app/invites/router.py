from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, status

from app.dependencies import (
    WorkspaceAccess,
    get_db,
    require_workspace_admin,
)
from app.invites import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/invites",
    tags=["invites"],
)


@router.get(
    "",
    response_model=list[schemas.InviteResponse],
    status_code=status.HTTP_200_OK,
)
async def list_invites(
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.InviteResponse]:
    invites = await service.list_workspace_invites(db=db, workspace_id=access.workspace_id)
    return [schemas.InviteResponse(**inv) for inv in invites]


@router.post(
    "",
    response_model=schemas.InviteResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_invite(
    data: schemas.InviteCreate,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.InviteResponse:
    invite = await service.create_workspace_invite(
        db=db,
        workspace_id=access.workspace_id,
        email=str(data.email),
        role=data.role,
        inviter_id=access.user_id,
    )
    return schemas.InviteResponse(**invite)


@router.delete(
    "/{invite_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def revoke_invite(
    invite_id: UUID,
    access: WorkspaceAccess = Depends(require_workspace_admin),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.revoke_invite(
        db=db,
        invite_id=invite_id,
        workspace_id=access.workspace_id,
    )


@router.get(
    "/preview/{token}",
    response_model=schemas.InvitePreview,
    status_code=status.HTTP_200_OK,
    # No auth required — public endpoint for the accept page
)
async def get_invite_preview(
    token: str,
    workspace_slug: str,  # kept for URL consistency, not used in query
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.InvitePreview:
    preview = await service.get_invite_preview(db=db, token=token)
    return schemas.InvitePreview(
        workspace_name=preview["workspace_name"],
        workspace_slug=preview["workspace_slug"],
        inviter_email=preview["inviter_email"],
        role=preview["role"],
        email=preview["email"],
    )
