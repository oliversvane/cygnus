from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class FolderCreate(BaseModel):
    name: str
    parent_id: UUID | None = None


class FolderUpdate(BaseModel):
    name: str | None = None
    parent_id: UUID | None = None  # move folder


class FolderResponse(BaseModel):
    id: UUID
    project_id: UUID
    parent_id: UUID | None = None
    name: str
    created_by: UUID | None = None
    created_at: datetime


class FileUploadResponse(BaseModel):
    id: UUID
    project_id: UUID
    folder_id: UUID | None = None
    name: str
    description: str | None = None
    owner_id: UUID | None = None
    mime_type: str
    size_bytes: int
    download_url: str
    version_number: int
    created_at: datetime


class FileVersionResponse(BaseModel):
    id: UUID
    version_number: int
    storage_path: str = ""  # excluded from output
    mime_type: str
    size_bytes: int
    version_note: str | None = None
    uploaded_by: UUID | None = None
    download_url: str = ""
    created_at: datetime


class FileDetailResponse(BaseModel):
    id: UUID
    project_id: UUID
    folder_id: UUID | None = None
    name: str
    description: str | None = None
    owner_id: UUID | None = None
    owner_email: str | None = None
    mime_type: str = ""
    size_bytes: int = 0
    download_url: str = ""
    current_version_id: UUID | None = None
    versions: list[FileVersionResponse] = []
    linked_issues: list[dict] = []
    created_at: datetime
    updated_at: datetime


class FileUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    folder_id: UUID | None = None  # move file


class BreadcrumbItem(BaseModel):
    id: UUID | None = None
    name: str


class FilesListResponse(BaseModel):
    folder: FolderResponse | None = None
    breadcrumb: list[BreadcrumbItem] = []
    folders: list[FolderResponse] = []
    files: list[FileUploadResponse] = []
    total_files: int = 0
    total_size_bytes: int = 0
