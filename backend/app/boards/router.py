from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, status

from app.boards import schemas, service
from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_config,
)
from app.exceptions import NotFoundError

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/boards",
    tags=["boards"],
)


@router.get(
    "",
    response_model=list[schemas.BoardResponse],
    status_code=status.HTTP_200_OK,
)
async def list_boards(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.BoardResponse]:
    boards = await service.list_boards(db=db, project_id=access.project_id)
    return [schemas.BoardResponse(**b) for b in boards]


@router.post(
    "",
    response_model=schemas.BoardResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_board(
    data: schemas.BoardCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.BoardResponse:
    board = await service.create_board(db=db, project_id=access.project_id, data=data)
    return schemas.BoardResponse(**board)


@router.get(
    "/{board_id}",
    status_code=status.HTTP_200_OK,
)
async def get_board(
    board_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    row = await db.fetchrow(
        "SELECT id FROM boards WHERE id = $1 AND project_id = $2",
        board_id,
        access.project_id,
    )
    if not row:
        raise NotFoundError("Board")
    board = await service.get_board(db=db, board_id=board_id)
    board["issues"] = await service.get_board_issues(db=db, board_id=board_id)
    return board


@router.patch(
    "/{board_id}/columns/{column_id}",
    response_model=schemas.BoardColumnInfo,
    status_code=status.HTTP_200_OK,
)
async def update_board_column(
    board_id: UUID,
    column_id: UUID,
    data: schemas.BoardColumnUpdate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.BoardColumnInfo:
    board_row = await db.fetchrow(
        "SELECT id FROM boards WHERE id = $1 AND project_id = $2",
        board_id,
        access.project_id,
    )
    if not board_row:
        raise NotFoundError("Board")
    col_row = await db.fetchrow(
        "SELECT id FROM board_columns WHERE id = $1 AND board_id = $2",
        column_id,
        board_id,
    )
    if not col_row:
        raise NotFoundError("Board column")
    column = await service.update_board_column(db=db, column_id=column_id, data=data)
    return schemas.BoardColumnInfo(**column)


@router.patch(
    "/{board_id}/swimlane",
    status_code=status.HTTP_200_OK,
)
async def update_swimlane(
    board_id: UUID,
    data: schemas.SwimlaneConfigUpdate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    board_row = await db.fetchrow(
        "SELECT id FROM boards WHERE id = $1 AND project_id = $2",
        board_id,
        access.project_id,
    )
    if not board_row:
        raise NotFoundError("Board")
    return await service.update_swimlane(
        db=db,
        board_id=board_id,
        swimlane_by=data.swimlane_by,
    )


@router.post(
    "/{board_id}/columns",
    response_model=schemas.BoardColumnInfo,
    status_code=status.HTTP_201_CREATED,
)
async def add_board_column(
    board_id: UUID,
    data: schemas.BoardColumnCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.BoardColumnInfo:
    """Add a column to a board."""
    board_row = await db.fetchrow(
        "SELECT id FROM boards WHERE id = $1 AND project_id = $2",
        board_id,
        access.project_id,
    )
    if not board_row:
        raise NotFoundError("Board")
    column = await service.add_column(db=db, board_id=board_id, data=data)
    return schemas.BoardColumnInfo(**column)


@router.delete(
    "/{board_id}/columns/{column_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_board_column(
    board_id: UUID,
    column_id: UUID,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Remove a column from a board."""
    board_row = await db.fetchrow(
        "SELECT id FROM boards WHERE id = $1 AND project_id = $2",
        board_id,
        access.project_id,
    )
    if not board_row:
        raise NotFoundError("Board")
    await service.delete_column(db=db, board_id=board_id, column_id=column_id)
