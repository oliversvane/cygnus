import uuid
from uuid import UUID

import asyncpg
import httpx

from app.config import settings
from app.exceptions import ConflictError, ForbiddenError, NotFoundError

# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------

async def get_signed_download_url(storage_path: str) -> str:
    """Return a 1-hour signed download URL from Supabase Storage."""
    if not settings.supabase_service_role_key:
        return ""

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{settings.supabase_url}/storage/v1/object/sign"
                f"/{settings.storage_bucket_project_files}/{storage_path}",
                headers={
                    "Authorization": f"Bearer {settings.supabase_service_role_key}",
                    "Content-Type": "application/json",
                },
                json={"expiresIn": 3600},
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
    return ""


async def upload_to_storage(
    file_content: bytes,
    storage_path: str,
    mime_type: str,
) -> bool:
    """Upload bytes to Supabase Storage project-files bucket. Returns True on success."""
    if not settings.supabase_service_role_key:
        return False

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{settings.supabase_url}/storage/v1/object"
                f"/{settings.storage_bucket_project_files}/{storage_path}",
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


# ---------------------------------------------------------------------------
# Breadcrumb helper
# ---------------------------------------------------------------------------

async def _build_breadcrumb(
    db: asyncpg.Connection,
    folder_id: UUID | None,
    project_id: UUID,
) -> list[dict]:
    """
    Walk parent_id chain upward and return breadcrumb from root → current.
    Always starts with {"id": None, "name": "Files"} as the root.
    """
    crumbs: list[dict] = []
    current_id = folder_id
    while current_id is not None:
        row = await db.fetchrow(
            "SELECT id, parent_id, name FROM project_file_folders WHERE id = $1 AND project_id = $2",
            current_id,
            project_id,
        )
        if not row:
            break
        crumbs.append({"id": row["id"], "name": row["name"]})
        current_id = row["parent_id"]
    crumbs.reverse()
    return [{"id": None, "name": "Files"}] + crumbs


# ---------------------------------------------------------------------------
# list_files
# ---------------------------------------------------------------------------

async def list_files(
    db: asyncpg.Connection,
    project_id: UUID,
    folder_id: UUID | None = None,
    q: str | None = None,
    sort: str = "updated_desc",
) -> dict:
    """
    Return folders + files for the given context.
    - q provided: project-wide search across name, description, version_note.
    - folder_id provided: list that folder's direct children.
    - Neither: list root (folder_id IS NULL).
    """
    order_sql = {
        "updated_desc": "pf.updated_at DESC",
        "updated_asc": "pf.updated_at ASC",
        "name_asc": "pf.name ASC",
        "name_desc": "pf.name DESC",
        "size_desc": "COALESCE(pfv.size_bytes, 0) DESC",
        "size_asc": "COALESCE(pfv.size_bytes, 0) ASC",
    }.get(sort, "pf.updated_at DESC")

    # --- folders ---
    if q:
        folders: list[asyncpg.Record] = []
    elif folder_id is not None:
        folders = await db.fetch(
            """
            SELECT id, project_id, parent_id, name, created_by, created_at
            FROM project_file_folders
            WHERE project_id = $1 AND parent_id = $2
            ORDER BY name ASC
            """,
            project_id,
            folder_id,
        )
    else:
        folders = await db.fetch(
            """
            SELECT id, project_id, parent_id, name, created_by, created_at
            FROM project_file_folders
            WHERE project_id = $1 AND parent_id IS NULL
            ORDER BY name ASC
            """,
            project_id,
        )

    # --- files ---
    if q:
        pattern = f"%{q}%"
        file_rows = await db.fetch(
            f"""
            SELECT DISTINCT ON (pf.id)
                pf.id, pf.project_id, pf.folder_id, pf.name, pf.description,
                pf.owner_id, pf.current_version_id, pf.created_at, pf.updated_at,
                pfv.mime_type, pfv.size_bytes, pfv.storage_path,
                pfv.version_number
            FROM project_files pf
            LEFT JOIN project_file_versions pfv ON pfv.id = pf.current_version_id
            LEFT JOIN project_file_versions pfv_all ON pfv_all.file_id = pf.id
            WHERE pf.project_id = $1
              AND (
                  pf.name ILIKE $2
                  OR pf.description ILIKE $2
                  OR pfv_all.version_note ILIKE $2
              )
            ORDER BY pf.id, {order_sql}
            """,
            project_id,
            pattern,
        )
    elif folder_id is not None:
        file_rows = await db.fetch(
            f"""
            SELECT pf.id, pf.project_id, pf.folder_id, pf.name, pf.description,
                   pf.owner_id, pf.current_version_id, pf.created_at, pf.updated_at,
                   pfv.mime_type, pfv.size_bytes, pfv.storage_path,
                   pfv.version_number
            FROM project_files pf
            LEFT JOIN project_file_versions pfv ON pfv.id = pf.current_version_id
            WHERE pf.project_id = $1 AND pf.folder_id = $2
            ORDER BY {order_sql}
            """,
            project_id,
            folder_id,
        )
    else:
        file_rows = await db.fetch(
            f"""
            SELECT pf.id, pf.project_id, pf.folder_id, pf.name, pf.description,
                   pf.owner_id, pf.current_version_id, pf.created_at, pf.updated_at,
                   pfv.mime_type, pfv.size_bytes, pfv.storage_path,
                   pfv.version_number
            FROM project_files pf
            LEFT JOIN project_file_versions pfv ON pfv.id = pf.current_version_id
            WHERE pf.project_id = $1 AND pf.folder_id IS NULL
            ORDER BY {order_sql}
            """,
            project_id,
        )

    # Build file dicts with signed URLs
    files: list[dict] = []
    for row in file_rows:
        item = dict(row)
        storage_path = item.pop("storage_path", None) or ""
        item["download_url"] = await get_signed_download_url(storage_path) if storage_path else ""
        item["mime_type"] = item.get("mime_type") or ""
        item["size_bytes"] = item.get("size_bytes") or 0
        item["version_number"] = item.get("version_number") or 1
        files.append(item)

    # Project-wide totals
    totals_row = await db.fetchrow(
        """
        SELECT COUNT(DISTINCT pf.id) as total_files,
               COALESCE(SUM(pfv.size_bytes), 0) as total_size_bytes
        FROM project_files pf
        LEFT JOIN project_file_versions pfv ON pfv.id = pf.current_version_id
        WHERE pf.project_id = $1
        """,
        project_id,
    )

    # Current folder detail
    folder_detail: dict | None = None
    if folder_id is not None:
        folder_row = await db.fetchrow(
            """SELECT id, project_id, parent_id, name, created_by, created_at
               FROM project_file_folders WHERE id = $1 AND project_id = $2""",
            folder_id,
            project_id,
        )
        if folder_row:
            folder_detail = dict(folder_row)

    breadcrumb = await _build_breadcrumb(db, folder_id, project_id)

    return {
        "folder": folder_detail,
        "breadcrumb": breadcrumb,
        "folders": [dict(f) for f in folders],
        "files": files,
        "total_files": totals_row["total_files"] if totals_row else 0,
        "total_size_bytes": totals_row["total_size_bytes"] if totals_row else 0,
    }


# ---------------------------------------------------------------------------
# get_file
# ---------------------------------------------------------------------------

async def get_file(
    db: asyncpg.Connection,
    file_id: UUID,
    project_id: UUID,
) -> dict:
    """Return full file detail including version history and linked issues."""
    row = await db.fetchrow(
        """
        SELECT pf.id, pf.project_id, pf.folder_id, pf.name, pf.description,
               pf.owner_id, pf.current_version_id, pf.created_at, pf.updated_at,
               u.email as owner_email
        FROM project_files pf
        LEFT JOIN auth.users u ON u.id = pf.owner_id
        WHERE pf.id = $1 AND pf.project_id = $2
        """,
        file_id,
        project_id,
    )
    if not row:
        raise NotFoundError("File")

    file_data = dict(row)

    # Versions
    version_rows = await db.fetch(
        """
        SELECT id, version_number, storage_path, mime_type, size_bytes,
               version_note, uploaded_by, created_at
        FROM project_file_versions
        WHERE file_id = $1
        ORDER BY version_number DESC
        """,
        file_id,
    )
    versions: list[dict] = []
    current_mime = ""
    current_size = 0
    current_url = ""
    for vrow in version_rows:
        v = dict(vrow)
        storage_path = v.get("storage_path") or ""
        v["download_url"] = await get_signed_download_url(storage_path) if storage_path else ""
        v["storage_path"] = ""  # don't expose raw path
        versions.append(v)
        # Use current version for top-level fields
        if file_data["current_version_id"] and v["id"] == file_data["current_version_id"]:
            current_mime = v.get("mime_type") or ""
            current_size = v.get("size_bytes") or 0
            current_url = v["download_url"]

    # Fallback to latest if current_version_id not matched
    if not current_mime and versions:
        current_mime = versions[0].get("mime_type") or ""
        current_size = versions[0].get("size_bytes") or 0
        current_url = versions[0].get("download_url") or ""

    file_data["mime_type"] = current_mime
    file_data["size_bytes"] = current_size
    file_data["download_url"] = current_url
    file_data["versions"] = versions

    # Linked issues
    issue_rows = await db.fetch(
        """
        SELECT i.id, i.key, i.title
        FROM project_file_issue_links pfil
        JOIN issues i ON i.id = pfil.issue_id
        WHERE pfil.file_id = $1
        ORDER BY i.key ASC
        """,
        file_id,
    )
    file_data["linked_issues"] = [dict(ir) for ir in issue_rows]

    return file_data


# ---------------------------------------------------------------------------
# Folder operations
# ---------------------------------------------------------------------------

async def create_folder(
    db: asyncpg.Connection,
    project_id: UUID,
    name: str,
    parent_id: UUID | None,
    created_by: UUID,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO project_file_folders (project_id, parent_id, name, created_by)
        VALUES ($1, $2, $3, $4)
        RETURNING id, project_id, parent_id, name, created_by, created_at
        """,
        project_id,
        parent_id,
        name,
        created_by,
    )
    return dict(row)


async def update_folder(
    db: asyncpg.Connection,
    folder_id: UUID,
    project_id: UUID,
    data,
) -> dict:
    """Update a folder. Uses model_fields_set to distinguish explicit None (move to root)
    from omitted field (keep current parent)."""
    existing = await db.fetchrow(
        """SELECT id, project_id, parent_id, name, created_by, created_at
           FROM project_file_folders WHERE id = $1 AND project_id = $2""",
        folder_id,
        project_id,
    )
    if not existing:
        raise NotFoundError("Folder")

    new_name = data.name if data.name is not None else existing["name"]
    # Use model_fields_set: if parent_id was explicitly sent (even as null), apply it
    if "parent_id" in data.model_fields_set:
        new_parent = data.parent_id  # None = move to root
    else:
        new_parent = existing["parent_id"]  # not sent = keep current

    row = await db.fetchrow(
        """
        UPDATE project_file_folders
        SET name = $1, parent_id = $2
        WHERE id = $3 AND project_id = $4
        RETURNING id, project_id, parent_id, name, created_by, created_at
        """,
        new_name,
        new_parent,
        folder_id,
        project_id,
    )
    return dict(row)


async def delete_folder(
    db: asyncpg.Connection,
    folder_id: UUID,
    project_id: UUID,
) -> None:
    existing = await db.fetchrow(
        "SELECT id FROM project_file_folders WHERE id = $1 AND project_id = $2",
        folder_id,
        project_id,
    )
    if not existing:
        raise NotFoundError("Folder")

    # Refuse to delete non-empty folder
    child_folder = await db.fetchval(
        "SELECT id FROM project_file_folders WHERE parent_id = $1 LIMIT 1",
        folder_id,
    )
    if child_folder:
        raise ConflictError("Folder contains sub-folders; move or delete them first")

    child_file = await db.fetchval(
        "SELECT id FROM project_files WHERE folder_id = $1 LIMIT 1",
        folder_id,
    )
    if child_file:
        raise ConflictError("Folder contains files; move or delete them first")

    await db.execute(
        "DELETE FROM project_file_folders WHERE id = $1 AND project_id = $2",
        folder_id,
        project_id,
    )


# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------

async def upload_file(
    db: asyncpg.Connection,
    project_id: UUID,
    folder_id: UUID | None,
    file_bytes: bytes,
    filename: str,
    mime_type: str,
    size_bytes: int,
    owner_id: UUID,
    workspace_id: UUID,
) -> dict:
    file_id = uuid.uuid4()
    safe_name = filename.replace("/", "_").replace("..", "_")
    storage_path = (
        f"{workspace_id}/{project_id}/project-files/{file_id}/1/{uuid.uuid4()}_{safe_name}"
    )

    uploaded = await upload_to_storage(file_bytes, storage_path, mime_type)
    if not uploaded:
        from fastapi import HTTPException, status
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )

    async with db.transaction():
        file_row = await db.fetchrow(
            """
            INSERT INTO project_files (id, project_id, folder_id, name, owner_id)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id, project_id, folder_id, name, description, owner_id, current_version_id, created_at, updated_at
            """,
            file_id,
            project_id,
            folder_id,
            safe_name,
            owner_id,
        )

        version_row = await db.fetchrow(
            """
            INSERT INTO project_file_versions
                (file_id, version_number, storage_path, mime_type, size_bytes, uploaded_by)
            VALUES ($1, 1, $2, $3, $4, $5)
            RETURNING id, version_number, mime_type, size_bytes, uploaded_by, created_at
            """,
            file_id,
            storage_path,
            mime_type,
            size_bytes,
            owner_id,
        )

        await db.execute(
            "UPDATE project_files SET current_version_id = $1 WHERE id = $2",
            version_row["id"],
            file_id,
        )

    download_url = await get_signed_download_url(storage_path)

    result = dict(file_row)
    result["mime_type"] = mime_type
    result["size_bytes"] = size_bytes
    result["download_url"] = download_url
    result["version_number"] = 1
    result["current_version_id"] = version_row["id"]
    return result


# ---------------------------------------------------------------------------
# Upload new version
# ---------------------------------------------------------------------------

async def upload_new_version(
    db: asyncpg.Connection,
    file_id: UUID,
    project_id: UUID,
    file_bytes: bytes,
    filename: str,
    mime_type: str,
    size_bytes: int,
    uploaded_by: UUID,
    workspace_id: UUID,
    version_note: str | None = None,
) -> dict:
    file_row = await db.fetchrow(
        "SELECT id, owner_id FROM project_files WHERE id = $1 AND project_id = $2",
        file_id,
        project_id,
    )
    if not file_row:
        raise NotFoundError("File")

    max_version = await db.fetchval(
        "SELECT COALESCE(MAX(version_number), 0) FROM project_file_versions WHERE file_id = $1",
        file_id,
    )
    new_version_number = max_version + 1

    safe_name = filename.replace("/", "_").replace("..", "_")
    storage_path = (
        f"{workspace_id}/{project_id}/project-files/{file_id}"
        f"/{new_version_number}/{uuid.uuid4()}_{safe_name}"
    )

    uploaded = await upload_to_storage(file_bytes, storage_path, mime_type)
    if not uploaded:
        from fastapi import HTTPException, status
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )

    async with db.transaction():
        version_row = await db.fetchrow(
            """
            INSERT INTO project_file_versions
                (file_id, version_number, storage_path, mime_type, size_bytes, uploaded_by, version_note)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING id, version_number, mime_type, size_bytes, version_note, uploaded_by, created_at
            """,
            file_id,
            new_version_number,
            storage_path,
            mime_type,
            size_bytes,
            uploaded_by,
            version_note,
        )

        await db.execute(
            "UPDATE project_files SET current_version_id = $1, updated_at = NOW() WHERE id = $2",
            version_row["id"],
            file_id,
        )

    download_url = await get_signed_download_url(storage_path)
    result = dict(version_row)
    result["download_url"] = download_url
    result["storage_path"] = ""
    return result


# ---------------------------------------------------------------------------
# Update file metadata
# ---------------------------------------------------------------------------

async def update_file(
    db: asyncpg.Connection,
    file_id: UUID,
    project_id: UUID,
    name: str | None,
    description: str | None,
    folder_id: UUID | None,
    user_id: UUID,
    is_admin: bool,
) -> dict:
    existing = await db.fetchrow(
        "SELECT id, owner_id FROM project_files WHERE id = $1 AND project_id = $2",
        file_id,
        project_id,
    )
    if not existing:
        raise NotFoundError("File")
    if existing["owner_id"] != user_id and not is_admin:
        raise ForbiddenError("Only the file owner or an admin can update this file")

    # Build dynamic SET clause
    sets = []
    params: list = []
    idx = 1
    if name is not None:
        sets.append(f"name = ${idx}")
        params.append(name)
        idx += 1
    if description is not None:
        sets.append(f"description = ${idx}")
        params.append(description)
        idx += 1
    if folder_id is not None:
        sets.append(f"folder_id = ${idx}")
        params.append(folder_id)
        idx += 1
    if not sets:
        # Nothing to update — just return current state
        return await get_file(db, file_id, project_id)

    sets.append("updated_at = NOW()")
    params.extend([file_id, project_id])
    set_clause = ", ".join(sets)

    await db.execute(
        f"UPDATE project_files SET {set_clause} WHERE id = ${idx} AND project_id = ${idx + 1}",
        *params,
    )
    return await get_file(db, file_id, project_id)


# ---------------------------------------------------------------------------
# Delete file
# ---------------------------------------------------------------------------

async def delete_file(
    db: asyncpg.Connection,
    file_id: UUID,
    project_id: UUID,
    user_id: UUID,
    is_admin: bool,
) -> None:
    existing = await db.fetchrow(
        "SELECT id, owner_id FROM project_files WHERE id = $1 AND project_id = $2",
        file_id,
        project_id,
    )
    if not existing:
        raise NotFoundError("File")
    if existing["owner_id"] != user_id and not is_admin:
        raise ForbiddenError("Only the file owner or an admin can delete this file")

    await db.execute(
        "DELETE FROM project_files WHERE id = $1 AND project_id = $2",
        file_id,
        project_id,
    )


# ---------------------------------------------------------------------------
# Issue links
# ---------------------------------------------------------------------------

async def link_issue(
    db: asyncpg.Connection,
    file_id: UUID,
    issue_id: UUID,
) -> None:
    file_exists = await db.fetchval(
        "SELECT id FROM project_files WHERE id = $1",
        file_id,
    )
    if not file_exists:
        raise NotFoundError("File")

    issue_exists = await db.fetchval(
        "SELECT id FROM issues WHERE id = $1",
        issue_id,
    )
    if not issue_exists:
        raise NotFoundError("Issue")

    await db.execute(
        """
        INSERT INTO project_file_issue_links (file_id, issue_id)
        VALUES ($1, $2)
        ON CONFLICT DO NOTHING
        """,
        file_id,
        issue_id,
    )


async def unlink_issue(
    db: asyncpg.Connection,
    file_id: UUID,
    issue_id: UUID,
) -> None:
    await db.execute(
        "DELETE FROM project_file_issue_links WHERE file_id = $1 AND issue_id = $2",
        file_id,
        issue_id,
    )
