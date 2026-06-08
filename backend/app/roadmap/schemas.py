from datetime import date
from uuid import UUID

from pydantic import BaseModel


class EpicTimelineItem(BaseModel):
    issue_id: UUID
    issue_key: str
    title: str
    start_date: date | None = None
    end_date: date | None = None
    color: str | None = None
    row_position: int | None = None
    status: str | None = None
    status_id: UUID | None = None
    assignees: list[dict] = []


class EpicTimelineUpdate(BaseModel):
    start_date: date | None = None
    end_date: date | None = None
    color: str | None = None
    row_position: int | None = None


class ReleaseResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    description: str | None = None
    release_date: date | None = None
    status: str | None = None


class ReleaseCreate(BaseModel):
    name: str
    description: str | None = None
    release_date: date | None = None
    status: str = "planned"


class MilestoneResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    description: str | None = None
    due_date: date | None = None


class MilestoneCreate(BaseModel):
    name: str
    description: str | None = None
    due_date: date | None = None


class RoadmapResponse(BaseModel):
    epics: list[EpicTimelineItem]
    releases: list[ReleaseResponse]
    milestones: list[MilestoneResponse]
