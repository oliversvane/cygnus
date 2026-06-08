from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class AttachmentResponse(BaseModel):
    id: UUID
    issue_id: UUID
    uploader_id: UUID
    filename: str
    mime_type: str | None = None
    size_bytes: int | None = None
    storage_path: str = ""
    download_url: str | None = None
    created_at: datetime

    def model_dump(self, **kwargs) -> dict:
        data = super().model_dump(**kwargs)
        data.pop("storage_path", None)
        return data
