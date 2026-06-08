from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    WorkspaceAccess,
    get_current_user,
    get_db,
    require_workspace_member,
)
from app.middleware.auth import UserContext
from app.notifications import schemas, service

router = APIRouter(prefix="/notifications", tags=["notifications"])


@router.get(
    "",
    response_model=schemas.PaginatedNotifications,
    status_code=status.HTTP_200_OK,
)
async def list_notifications(
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
    unread_only: bool = Query(False),
    page: int = Query(1, ge=1),
    page_size: int = Query(30, ge=1, le=100),
) -> schemas.PaginatedNotifications:
    items, total, unread_count = await service.list_notifications(
        db=db,
        user_id=user.id,
        unread_only=unread_only,
        page=page,
        page_size=page_size,
    )
    return schemas.PaginatedNotifications(
        items=[schemas.NotificationResponse(**n) for n in items],
        total=total,
        unread_count=unread_count,
    )


@router.post(
    "/{notification_id}/read",
    status_code=status.HTTP_200_OK,
)
async def mark_read(
    notification_id: UUID,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    await service.mark_read(db=db, notification_id=notification_id, user_id=user.id)
    return {"status": "ok"}


@router.post(
    "/read-all",
    status_code=status.HTTP_200_OK,
)
async def mark_all_read(
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
    workspace_id: UUID | None = Query(None),
) -> dict:
    count = await service.mark_all_read(
        db=db,
        user_id=user.id,
        workspace_id=workspace_id,
    )
    return {"marked_read": count}


@router.get(
    "/preferences/{workspace_slug}",
    response_model=list[schemas.PreferenceResponse],
    status_code=status.HTTP_200_OK,
)
async def get_preferences(
    workspace_slug: str,
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.PreferenceResponse]:
    prefs = await service.get_preferences(
        db=db,
        user_id=access.user_id,
        workspace_id=access.workspace_id,
    )
    return [schemas.PreferenceResponse(**p) for p in prefs]


@router.patch(
    "/preferences/{workspace_slug}",
    response_model=schemas.PreferenceResponse,
    status_code=status.HTTP_200_OK,
)
async def update_preference(
    workspace_slug: str,
    data: schemas.PreferenceUpdate,
    channel: str = Query(...),
    event_type: str = Query(...),
    access: WorkspaceAccess = Depends(require_workspace_member),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.PreferenceResponse:
    pref = await service.update_preference(
        db=db,
        user_id=access.user_id,
        workspace_id=access.workspace_id,
        channel=channel,
        event_type=event_type,
        data=data.model_dump(),
    )
    return schemas.PreferenceResponse(**pref)
