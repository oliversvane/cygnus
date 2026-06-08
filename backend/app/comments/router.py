from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, status

from app.comments import schemas, service
from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_write,
)
from app.exceptions import NotFoundError

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/issues/{issue_key}/comments",
    tags=["comments"],
)


async def _resolve_issue_id(
    issue_key: str,
    access: ProjectAccess,
    db: asyncpg.Connection,
) -> UUID:
    row = await db.fetchrow(
        "SELECT id FROM issues WHERE key = $1 AND project_id = $2",
        issue_key,
        access.project_id,
    )
    if not row:
        raise NotFoundError("Issue")
    return row["id"]


@router.get(
    "",
    response_model=list[schemas.CommentResponse],
    status_code=status.HTTP_200_OK,
)
async def list_comments(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.CommentResponse]:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    comments = await service.list_comments(db=db, issue_id=issue_id)
    return [schemas.CommentResponse(**c) for c in comments]


@router.post(
    "",
    response_model=schemas.CommentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_comment(
    issue_key: str,
    data: schemas.CommentCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.CommentResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    comment = await service.create_comment(
        db=db,
        issue_id=issue_id,
        author_id=access.user_id,
        body=data.body,
        parent_id=data.parent_id,
    )
    return schemas.CommentResponse(**comment)


@router.patch(
    "/{comment_id}",
    response_model=schemas.CommentResponse,
    status_code=status.HTTP_200_OK,
)
async def update_comment(
    issue_key: str,
    comment_id: UUID,
    data: schemas.CommentUpdate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.CommentResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    row = await db.fetchrow(
        "SELECT id FROM comments WHERE id = $1 AND issue_id = $2",
        comment_id,
        issue_id,
    )
    if not row:
        raise NotFoundError("Comment")
    comment = await service.update_comment(
        db=db,
        comment_id=comment_id,
        body=data.body,
        editor_id=access.user_id,
    )
    return schemas.CommentResponse(**comment)


@router.delete(
    "/{comment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_comment(
    issue_key: str,
    comment_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    row = await db.fetchrow(
        "SELECT id FROM comments WHERE id = $1 AND issue_id = $2",
        comment_id,
        issue_id,
    )
    if not row:
        raise NotFoundError("Comment")
    is_admin = access.workspace_role in ("owner", "admin")
    await service.delete_comment(
        db=db,
        comment_id=comment_id,
        deleter_id=access.user_id,
        is_admin=is_admin,
    )


@router.post(
    "/{comment_id}/reactions",
    status_code=status.HTTP_200_OK,
)
async def add_reaction(
    issue_key: str,
    comment_id: UUID,
    emoji: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    comment = await db.fetchrow(
        "SELECT id FROM comments WHERE id = $1 AND issue_id = $2",
        comment_id, issue_id,
    )
    if not comment:
        raise NotFoundError("Comment")
    await service.add_reaction(
        db=db,
        comment_id=comment_id,
        user_id=access.user_id,
        emoji=emoji,
    )
    return {"status": "ok"}


@router.delete(
    "/{comment_id}/reactions/{emoji}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_reaction(
    issue_key: str,
    comment_id: UUID,
    emoji: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    comment = await db.fetchrow(
        "SELECT id FROM comments WHERE id = $1 AND issue_id = $2",
        comment_id, issue_id,
    )
    if not comment:
        raise NotFoundError("Comment")
    await service.remove_reaction(
        db=db,
        comment_id=comment_id,
        user_id=access.user_id,
        emoji=emoji,
    )
