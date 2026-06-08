from datetime import date, datetime
from uuid import UUID

from pydantic import BaseModel


class SprintVelocity(BaseModel):
    committed_points: float | None = None
    completed_points: float | None = None


class SprintCreate(BaseModel):
    name: str
    goal: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    board_id: UUID | None = None


class SprintUpdate(BaseModel):
    name: str | None = None
    goal: str | None = None
    start_date: date | None = None
    end_date: date | None = None


class SprintResponse(BaseModel):
    id: UUID
    project_id: UUID
    board_id: UUID | None = None
    name: str
    goal: str | None = None
    status: str
    start_date: date | None = None
    end_date: date | None = None
    completed_at: datetime | None = None
    velocity: SprintVelocity | None = None


class SprintIssueAdd(BaseModel):
    issue_ids: list[str]  # issue keys like ["PROJ-1", "PROJ-2"]
