from uuid import UUID

import asyncpg
import httpx

from app.config import settings
from app.exceptions import ForbiddenError, NotFoundError


async def get_signed_download_url(storage_path: str) -> str | None:
    """
    Call the Supabase Storage REST API to get a signed download URL.
    Returns None if the request fails.
    """
    if not settings.supabase_service_role_key:
        raise ValueError("Storage service key not configured — cannot generate download URL")

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{settings.supabase_url}/storage/v1/object/sign/{settings.storage_bucket_attachments}/{storage_path}",
                headers={
                    "Authorization": f"Bearer {settings.supabase_service_role_key}",
                    "Content-Type": "application/json",
                },
                json={"expiresIn": 3600},  # 1 hour signed URL
                timeout=10.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                signed_url = data.get("signedURL") or data.get("signedUrl", "")
                if signed_url and not signed_url.startswith("http"):
                    signed_url = f"{settings.supabase_url}/storage/v1{signed_url}"
                return signed_url
        except httpx.RequestError:
            pass
    return None


async def list_attachments(
    db: asyncpg.Connection,
    issue_id: UUID,
) -> list[dict]:
    """Return all attachments for an issue, with signed download URLs."""
    rows = await db.fetch(
        """
        SELECT id, issue_id, uploader_id, filename, mime_type, size_bytes,
               storage_path, created_at
        FROM attachments
        WHERE issue_id = $1
        ORDER BY created_at DESC
        """,
        issue_id,
    )
    result = []
    for row in rows:
        item = dict(row)
        item["download_url"] = await get_signed_download_url(row["storage_path"])
        result.append(item)
    return result


async def create_attachment_record(
    db: asyncpg.Connection,
    issue_id: UUID,
    uploader_id: UUID,
    filename: str,
    storage_path: str,
    mime_type: str | None,
    size_bytes: int | None,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO attachments
            (issue_id, uploader_id, filename, storage_path, mime_type, size_bytes)
        VALUES ($1, $2, $3, $4, $5, $6)
        RETURNING id, issue_id, uploader_id, filename, mime_type, size_bytes,
                  storage_path, created_at
        """,
        issue_id,
        uploader_id,
        filename,
        storage_path,
        mime_type,
        size_bytes,
    )
    item = dict(row)
    item["download_url"] = await get_signed_download_url(storage_path)
    return item


async def delete_attachment(
    db: asyncpg.Connection,
    attachment_id: UUID,
    issue_id: UUID,
    user_id: UUID,
    is_admin: bool = False,
) -> str:
    """Delete an attachment record. Returns the storage_path for cleanup."""
    attachment = await db.fetchrow(
        "SELECT uploader_id, storage_path FROM attachments WHERE id = $1 AND issue_id = $2",
        attachment_id,
        issue_id,
    )
    if not attachment:
        raise NotFoundError("Attachment")
    if attachment["uploader_id"] != user_id and not is_admin:
        raise ForbiddenError("Only the uploader or an admin can delete this attachment")

    await db.execute(
        "DELETE FROM attachments WHERE id = $1 AND issue_id = $2",
        attachment_id,
        issue_id,
    )
    return attachment["storage_path"]


async def upload_to_supabase_storage(
    file_content: bytes,
    storage_path: str,
    mime_type: str,
) -> bool:
    """Upload file bytes directly to Supabase Storage. Returns True on success."""
    if not settings.supabase_service_role_key:
        return False

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{settings.supabase_url}/storage/v1/object/{settings.storage_bucket_attachments}/{storage_path}",
                headers={
                    "Authorization": f"Bearer {settings.supabase_service_role_key}",
                    "Content-Type": mime_type,
                    "x-upsert": "false",
                },
                content=file_content,
                timeout=60.0,
            )
            return resp.status_code in (200, 201)
        except httpx.RequestError:
            return False
