from datetime import date, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class AssigneeInfo(BaseModel):
    user_id: UUID
    email: str
    display_name: str | None = None
    avatar_url: str | None = None
    is_primary: bool = False


class LabelInfo(BaseModel):
    id: UUID
    name: str
    color: str


class StatusInfo(BaseModel):
    id: UUID
    name: str
    color: str
    category: str


class IssueTypeInfo(BaseModel):
    id: UUID
    name: str
    icon: str | None = None
    color: str | None = None


class IssueCreate(BaseModel):
    title: str
    issue_type_id: UUID | None = None
    status_id: UUID | None = None
    priority: str | None = None
    severity: str | None = None
    description: dict | None = None
    parent_id: UUID | None = None
    epic_id: UUID | None = None
    assignee_ids: list[UUID] = []
    label_ids: list[UUID] = []
    due_date: date | None = None
    estimate_points: float | None = None
    sprint_id: UUID | None = None


class IssueUpdate(BaseModel):
    title: str | None = None
    issue_type_id: UUID | None = None
    status_id: UUID | None = None
    priority: str | None = None
    severity: str | None = None
    description: dict | None = None
    parent_id: UUID | None = None
    epic_id: UUID | None = None
    due_date: date | None = None
    estimate_points: float | None = None
    estimate_time: int | None = None
    triage_status: str | None = None
    environment: str | None = None
    affected_version: str | None = None
    sprint_id: UUID | None = None
    rank: str | None = None


class IssueMoveRequest(BaseModel):
    status_id: UUID | None = None
    rank: str | None = None
    sprint_id: UUID | None = None


class IssueResponse(BaseModel):
    id: UUID
    workspace_id: UUID
    project_id: UUID
    key: str
    title: str
    description: dict | None = None
    issue_type_id: UUID | None = None
    issue_type: IssueTypeInfo | None = None
    parent_id: UUID | None = None
    parent_key: str | None = None
    epic_id: UUID | None = None
    status_id: UUID | None = None
    status: StatusInfo | None = None
    priority: str | None = None
    severity: str | None = None
    estimate_points: float | None = None
    estimate_time: int | None = None
    time_logged: int | None = None
    due_date: date | None = None
    reporter_id: UUID | None = None
    sprint_id: UUID | None = None
    rank: str | None = None
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    assignees: list[AssigneeInfo] = []
    labels: list[LabelInfo] = []


class IssueDetailResponse(IssueResponse):
    comments_count: int = 0
    watchers_count: int = 0
    checklist_count: int = 0
    custom_fields: dict[str, Any] = {}


class IssueListResponse(BaseModel):
    items: list[IssueResponse]
    total: int
    page: int
    page_size: int


class RelationCreate(BaseModel):
    target_key: str
    relation_type: str  # e.g. "blocks", "is_blocked_by", "duplicates", "relates_to"


class RelationResponse(BaseModel):
    id: UUID
    source_id: UUID
    target_id: UUID
    target_key: str
    relation_type: str


class AssigneeAdd(BaseModel):
    user_id: UUID
    is_primary: bool = False


class IssueLabelAdd(BaseModel):
    label_id: UUID


class ChecklistCreate(BaseModel):
    title: str
    position: int = 0


class ChecklistItemCreate(BaseModel):
    text: str
    position: int = 0


class ChecklistItemUpdate(BaseModel):
    text: str | None = None
    checked: bool | None = None
    position: int | None = None


class ChecklistResponse(BaseModel):
    id: UUID
    issue_id: UUID
    title: str
    position: int
    items: list[dict] = []


class ChecklistItemResponse(BaseModel):
    id: UUID
    checklist_id: UUID
    text: str
    checked: bool
    position: int


class CustomFieldValueSet(BaseModel):
    value: Any


# ---------------------------------------------------------------------------
# Worklog schemas
# ---------------------------------------------------------------------------

class WorklogCreate(BaseModel):
    duration_seconds: int
    description: str | None = None
    logged_at: date | None = None


class WorklogResponse(BaseModel):
    id: UUID
    issue_id: UUID
    user_id: UUID
    duration_seconds: int
    description: str | None = None
    logged_at: date
    created_at: datetime
