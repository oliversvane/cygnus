
import asyncpg
from fastapi import APIRouter, Depends, status

from app.auth import schemas, service
from app.dependencies import get_current_user, get_db
from app.middleware.auth import UserContext

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/invites/{token}/accept",
    response_model=schemas.WorkspaceRef,
    status_code=status.HTTP_200_OK,
)
async def accept_invite(
    token: str,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.WorkspaceRef:
    workspace = await service.accept_workspace_invite(
        db=db,
        token=token,
        user_id=user.id,
        user_email=user.email,
    )
    return schemas.WorkspaceRef(**workspace)


@router.get(
    "/me/workspaces",
    response_model=list[schemas.WorkspaceRef],
    status_code=status.HTTP_200_OK,
)
async def my_workspaces(
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.WorkspaceRef]:
    workspaces = await service.get_user_workspaces(db=db, user_id=user.id)
    return [schemas.WorkspaceRef(**w) for w in workspaces]


@router.get(
    "/me",
    response_model=schemas.UserProfile,
    status_code=status.HTTP_200_OK,
)
async def me(
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.UserProfile:
    row = await db.fetchrow(
        """
        SELECT id, email,
               raw_user_meta_data->>'display_name' as display_name,
               raw_user_meta_data->>'avatar_url' as avatar_url
        FROM auth.users
        WHERE id = $1
        """,
        user.id,
    )
    if not row:
        return schemas.UserProfile(id=user.id, email=user.email)
    return schemas.UserProfile(
        id=row["id"],
        email=row["email"],
        display_name=row["display_name"],
        avatar_url=row["avatar_url"],
    )


@router.patch(
    "/me",
    response_model=schemas.UserProfile,
    status_code=status.HTTP_200_OK,
)
async def update_me(
    data: schemas.ProfileUpdate,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.UserProfile:
    row = await service.update_user_profile(
        db=db,
        user_id=user.id,
        display_name=data.display_name,
        avatar_url=data.avatar_url,
    )
    return schemas.UserProfile(**row)
