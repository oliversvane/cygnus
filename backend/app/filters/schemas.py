from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class SavedFilterCreate(BaseModel):
    name: str
    filter_definition: dict[str, Any]
    is_shared: bool = False
    project_id: UUID | None = None


class SavedFilterUpdate(BaseModel):
    name: str | None = None
    filter_definition: dict[str, Any] | None = None
    is_shared: bool | None = None


class SavedFilterResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    project_id: UUID | None = None
    owner_id: UUID
    name: str
    filter_definition: dict[str, Any]
    is_shared: bool
    created_at: datetime
