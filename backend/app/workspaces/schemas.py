from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, field_validator


class WorkspaceCreate(BaseModel):
    name: str
    slug: str

    @field_validator("slug")
    @classmethod
    def slug_must_be_valid(cls, v: str) -> str:
        import re
        if not re.match(r"^[a-z0-9-]+$", v):
            raise ValueError("Slug must contain only lowercase letters, numbers, and hyphens")
        return v


class WorkspaceUpdate(BaseModel):
    name: str | None = None
    logo_url: str | None = None
    settings: dict | None = None


class WorkspaceResponse(BaseModel):
    id: UUID
    slug: str
    name: str
    logo_url: str | None = None
    owner_id: UUID
    settings: dict = {}
    created_at: datetime
    role: str
