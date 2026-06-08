import uuid
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.attachments import schemas, service
from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_write,
)
from app.exceptions import NotFoundError

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/issues/{issue_key}/attachments",
    tags=["attachments"],
)

# 50 MB max
MAX_FILE_SIZE = 50 * 1024 * 1024


async def _resolve_issue_id(
    issue_key: str,
    access: ProjectAccess,
    db: asyncpg.Connection,
) -> UUID:
    row = await db.fetchrow(
        "SELECT id FROM issues WHERE key = $1 AND project_id = $2 AND archived_at IS NULL",
        issue_key,
        access.project_id,
    )
    if not row:
        raise NotFoundError("Issue")
    return row["id"]


@router.get(
    "",
    response_model=list[schemas.AttachmentResponse],
    status_code=status.HTTP_200_OK,
)
async def list_attachments(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.AttachmentResponse]:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    attachments = await service.list_attachments(db=db, issue_id=issue_id)
    return [schemas.AttachmentResponse(**a) for a in attachments]


@router.post(
    "",
    response_model=schemas.AttachmentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_attachment(
    issue_key: str,
    file: UploadFile = File(...),
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.AttachmentResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)

    # Read file content with size guard
    content = await file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds the 50 MB limit",
        )

    # Build a unique storage path: workspace/project/issue/uuid_filename
    safe_name = (file.filename or "upload").replace("/", "_").replace("..", "_")
    storage_path = f"{access.workspace_id}/{access.project_id}/{issue_id}/{uuid.uuid4()}_{safe_name}"
    mime_type = file.content_type or "application/octet-stream"

    # Upload to Supabase Storage
    uploaded = await service.upload_to_supabase_storage(
        file_content=content,
        storage_path=storage_path,
        mime_type=mime_type,
    )
    if not uploaded:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )

    attachment = await service.create_attachment_record(
        db=db,
        issue_id=issue_id,
        uploader_id=access.user_id,
        filename=safe_name,
        storage_path=storage_path,
        mime_type=mime_type,
        size_bytes=len(content),
    )
    return schemas.AttachmentResponse(**attachment)


@router.delete(
    "/{attachment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_attachment(
    issue_key: str,
    attachment_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    is_admin = access.workspace_role in ("owner", "admin")
    storage_path = await service.delete_attachment(
        db=db,
        attachment_id=attachment_id,
        issue_id=issue_id,
        user_id=access.user_id,
        is_admin=is_admin,
    )
    # Attempt to remove from storage (best-effort; don't fail the request if it doesn't work)
    if storage_path:
        import httpx

        from app.config import settings
        if settings.supabase_service_role_key:
            async with httpx.AsyncClient() as client:
                try:
                    await client.delete(
                        f"{settings.supabase_url}/storage/v1/object/{settings.storage_bucket_attachments}/{storage_path}",
                        headers={"Authorization": f"Bearer {settings.supabase_service_role_key}"},
                        timeout=10.0,
                    )
                except httpx.RequestError:
                    pass
