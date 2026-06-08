from datetime import date, datetime
from uuid import UUID

from pydantic import BaseModel


class BurndownPoint(BaseModel):
    date: date
    remaining_points: float
    completed_points: float


class VelocityItem(BaseModel):
    sprint_id: UUID
    sprint_name: str
    committed: float
    completed: float


class CfdPoint(BaseModel):
    date: date
    status_name: str
    count: int


class CycleTimeItem(BaseModel):
    issue_key: str
    title: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    cycle_time_days: float | None = None


class WorkloadItem(BaseModel):
    user_id: UUID
    email: str
    display_name: str | None = None
    assigned_count: int
    in_progress_count: int
