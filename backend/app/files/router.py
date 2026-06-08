from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_write,
)
from app.files import schemas, service

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/files",
    tags=["files"],
)

# 200 MB max per file
MAX_FILE_SIZE = 200 * 1024 * 1024


# ---------------------------------------------------------------------------
# List / browse
# ---------------------------------------------------------------------------

@router.get(
    "",
    response_model=schemas.FilesListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_files(
    workspace_slug: str,
    project_key: str,
    folder_id: UUID | None = Query(default=None),
    q: str | None = Query(default=None),
    sort: str = Query(default="updated_desc"),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.FilesListResponse:
    result = await service.list_files(
        db=db,
        project_id=access.project_id,
        folder_id=folder_id,
        q=q,
        sort=sort,
    )
    return schemas.FilesListResponse(**result)


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------

@router.post(
    "/folders",
    response_model=schemas.FolderResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_folder(
    workspace_slug: str,
    project_key: str,
    body: schemas.FolderCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.FolderResponse:
    folder = await service.create_folder(
        db=db,
        project_id=access.project_id,
        name=body.name,
        parent_id=body.parent_id,
        created_by=access.user_id,
    )
    return schemas.FolderResponse(**folder)


@router.patch(
    "/folders/{folder_id}",
    response_model=schemas.FolderResponse,
    status_code=status.HTTP_200_OK,
)
async def update_folder(
    workspace_slug: str,
    project_key: str,
    folder_id: UUID,
    body: schemas.FolderUpdate,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.FolderResponse:
    folder = await service.update_folder(
        db=db,
        folder_id=folder_id,
        project_id=access.project_id,
        data=body,
    )
    return schemas.FolderResponse(**folder)


@router.delete(
    "/folders/{folder_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_folder(
    workspace_slug: str,
    project_key: str,
    folder_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.delete_folder(
        db=db,
        folder_id=folder_id,
        project_id=access.project_id,
    )


# ---------------------------------------------------------------------------
# File upload (supports multiple files)
# ---------------------------------------------------------------------------

@router.post(
    "",
    response_model=list[schemas.FileUploadResponse],
    status_code=status.HTTP_201_CREATED,
)
async def upload_files(
    workspace_slug: str,
    project_key: str,
    files: list[UploadFile] = File(...),
    folder_id: UUID | None = Form(default=None),
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.FileUploadResponse]:
    results: list[schemas.FileUploadResponse] = []
    for upload in files:
        content = await upload.read(MAX_FILE_SIZE + 1)
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File '{upload.filename}' exceeds the 200 MB limit",
            )
        mime_type = upload.content_type or "application/octet-stream"
        filename = upload.filename or "upload"

        record = await service.upload_file(
            db=db,
            project_id=access.project_id,
            folder_id=folder_id,
            file_bytes=content,
            filename=filename,
            mime_type=mime_type,
            size_bytes=len(content),
            owner_id=access.user_id,
            workspace_id=access.workspace_id,
        )
        results.append(schemas.FileUploadResponse(**record))
    return results


# ---------------------------------------------------------------------------
# File detail / update / delete
# ---------------------------------------------------------------------------

@router.get(
    "/{file_id}",
    response_model=schemas.FileDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_file(
    workspace_slug: str,
    project_key: str,
    file_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.FileDetailResponse:
    file_data = await service.get_file(db=db, file_id=file_id, project_id=access.project_id)
    return schemas.FileDetailResponse(**file_data)


@router.patch(
    "/{file_id}",
    response_model=schemas.FileDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def update_file(
    workspace_slug: str,
    project_key: str,
    file_id: UUID,
    body: schemas.FileUpdate,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.FileDetailResponse:
    is_admin = access.workspace_role in ("owner", "admin")
    file_data = await service.update_file(
        db=db,
        file_id=file_id,
        project_id=access.project_id,
        name=body.name,
        description=body.description,
        folder_id=body.folder_id,
        user_id=access.user_id,
        is_admin=is_admin,
    )
    return schemas.FileDetailResponse(**file_data)


@router.delete(
    "/{file_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_file(
    workspace_slug: str,
    project_key: str,
    file_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    is_admin = access.workspace_role in ("owner", "admin")
    await service.delete_file(
        db=db,
        file_id=file_id,
        project_id=access.project_id,
        user_id=access.user_id,
        is_admin=is_admin,
    )


# ---------------------------------------------------------------------------
# New version upload
# ---------------------------------------------------------------------------

@router.post(
    "/{file_id}/versions",
    response_model=schemas.FileVersionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_new_version(
    workspace_slug: str,
    project_key: str,
    file_id: UUID,
    file: UploadFile = File(...),
    version_note: str | None = Form(default=None),
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.FileVersionResponse:
    content = await file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds the 200 MB limit",
        )
    mime_type = file.content_type or "application/octet-stream"
    filename = file.filename or "upload"

    version_data = await service.upload_new_version(
        db=db,
        file_id=file_id,
        project_id=access.project_id,
        file_bytes=content,
        filename=filename,
        mime_type=mime_type,
        size_bytes=len(content),
        uploaded_by=access.user_id,
        workspace_id=access.workspace_id,
        version_note=version_note,
    )
    return schemas.FileVersionResponse(**version_data)


# ---------------------------------------------------------------------------
# Issue links
# ---------------------------------------------------------------------------

@router.post(
    "/{file_id}/links/issues",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def link_issue(
    workspace_slug: str,
    project_key: str,
    file_id: UUID,
    body: dict,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    # Accept either issue_id (UUID) or issue_key (e.g. "ACME-5")
    issue_id_raw = body.get("issue_id")
    issue_key = body.get("issue_key")
    issue_id: UUID | None = None

    if issue_key:
        row = await db.fetchrow(
            "SELECT id FROM issues WHERE key = $1 AND project_id = $2 AND archived_at IS NULL",
            issue_key, access.project_id,
        )
        if not row:
            raise HTTPException(status_code=404, detail=f"Issue '{issue_key}' not found")
        issue_id = row["id"]
    elif issue_id_raw:
        try:
            issue_id = UUID(str(issue_id_raw))
        except ValueError:
            raise HTTPException(status_code=422, detail="issue_id must be a valid UUID")
    else:
        raise HTTPException(status_code=422, detail="issue_id or issue_key is required")

    await service.link_issue(db=db, file_id=file_id, issue_id=issue_id)


@router.delete(
    "/{file_id}/links/issues/{issue_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def unlink_issue(
    workspace_slug: str,
    project_key: str,
    file_id: UUID,
    issue_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.unlink_issue(db=db, file_id=file_id, issue_id=issue_id)
