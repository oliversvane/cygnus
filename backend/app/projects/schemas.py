from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, field_validator


class ProjectCreate(BaseModel):
    name: str
    key: str
    description: str | None = None
    privacy: Literal["public", "private"] = "public"

    @field_validator("key")
    @classmethod
    def key_must_be_valid(cls, v: str) -> str:
        import re
        v = v.upper()
        if not re.match(r"^[A-Z][A-Z0-9]{1,9}$", v):
            raise ValueError(
                "Project key must be 2-10 uppercase letters/numbers starting with a letter"
            )
        return v


class ProjectUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    privacy: Literal["public", "private"] | None = None
    lead_id: UUID | None = None
    start_date: date | None = None
    end_date: date | None = None
    settings: dict | None = None


class ProjectResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    name: str
    key: str
    description: str | None = None
    privacy: str
    lead_id: UUID | None = None
    start_date: date | None = None
    end_date: date | None = None
    settings: dict = {}
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None


# ---------------------------------------------------------------------------
# Issue type schemas
# ---------------------------------------------------------------------------

class IssueTypeCreate(BaseModel):
    name: str
    icon: str | None = None
    color: str | None = None
    is_subtask: bool = False
    is_default: bool = False
    position: int = 0


class IssueTypeUpdate(BaseModel):
    name: str | None = None
    icon: str | None = None
    color: str | None = None
    position: int | None = None


class IssueTypeResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    icon: str | None = None
    color: str | None = None
    is_subtask: bool
    is_default: bool
    position: int
    created_at: datetime


# ---------------------------------------------------------------------------
# Custom field schemas
# ---------------------------------------------------------------------------

class CustomFieldCreate(BaseModel):
    name: str
    field_type: str
    config: dict | None = None
    position: int = 0


class CustomFieldUpdate(BaseModel):
    name: str | None = None
    config: dict | None = None
    position: int | None = None


class CustomFieldResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    field_type: str
    config: dict | None = None
    position: int


# ---------------------------------------------------------------------------
# Workflow / status / transition schemas
# ---------------------------------------------------------------------------

class StatusCreate(BaseModel):
    name: str
    color: str = '#6B7280'
    category: str = 'todo'  # todo, in_progress, done, cancelled
    position: int = 0


class StatusUpdate(BaseModel):
    name: str | None = None
    color: str | None = None
    category: str | None = None
    position: int | None = None


class StatusResponse(BaseModel):
    id: UUID
    workflow_id: UUID
    name: str
    color: str
    category: str
    position: int


class TransitionCreate(BaseModel):
    from_status_id: UUID | None = None  # None = "from any status"
    to_status_id: UUID


class TransitionResponse(BaseModel):
    id: UUID
    workflow_id: UUID
    from_status_id: UUID | None
    to_status_id: UUID


# ---------------------------------------------------------------------------
# Calendar schemas
# ---------------------------------------------------------------------------

class CalendarIssue(BaseModel):
    id: UUID
    key: str
    title: str
    due_date: date
    priority: str | None = None
    status_name: str | None = None
    status_color: str | None = None
    issue_type_name: str | None = None
    assignee_email: str | None = None


class CalendarRelease(BaseModel):
    id: UUID
    name: str
    release_date: date | None = None
    status: str | None = None


class CalendarMilestone(BaseModel):
    id: UUID
    name: str
    due_date: date | None = None


class CalendarSprint(BaseModel):
    id: UUID
    name: str
    start_date: date | None = None
    end_date: date | None = None
    status: str


class CalendarResponse(BaseModel):
    issues: list[CalendarIssue]
    releases: list[CalendarRelease]
    milestones: list[CalendarMilestone]
    sprints: list[CalendarSprint]
