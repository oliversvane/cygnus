from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class LabelCreate(BaseModel):
    name: str
    color: str = "#6B7280"
    project_id: UUID | None = None


class LabelUpdate(BaseModel):
    name: str | None = None
    color: str | None = None


class LabelResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    project_id: UUID | None = None
    name: str
    color: str
    created_at: datetime
