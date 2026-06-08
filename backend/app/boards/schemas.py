from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class BoardColumnInfo(BaseModel):
    id: UUID
    status_id: UUID | None = None
    name: str
    color: str | None = None
    wip_limit: int | None = None
    position: int


class BoardResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    board_type: str
    is_default: bool
    columns: list[BoardColumnInfo] = []
    config: dict[str, Any] = {}
    created_at: datetime


class BoardCreate(BaseModel):
    name: str
    board_type: str = "kanban"  # kanban | scrum


class BoardColumnUpdate(BaseModel):
    wip_limit: int | None = None
    position: int | None = None
    name: str | None = None
    color: str | None = None


class SwimlaneConfigUpdate(BaseModel):
    swimlane_by: str | None = None  # "assignee" | "epic" | "priority" | None


class BoardColumnCreate(BaseModel):
    status_id: UUID
    position: int
    name: str | None = None   # falls back to the status name when omitted
    color: str | None = None
    wip_limit: int | None = None
