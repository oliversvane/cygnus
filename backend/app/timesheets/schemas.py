from datetime import date, datetime
from uuid import UUID

from pydantic import BaseModel


class TimesheetEntry(BaseModel):
    id: UUID
    issue_id: UUID
    issue_key: str
    issue_title: str
    user_id: UUID
    user_email: str
    user_display_name: str | None = None
    duration_seconds: int
    description: str | None = None
    logged_at: date
    created_at: datetime
    can_delete: bool = False


class TimesheetListResponse(BaseModel):
    items: list[TimesheetEntry]
    total: int
    page: int
    page_size: int


class TimesheetUserTotal(BaseModel):
    user_id: UUID
    user_email: str
    user_display_name: str | None = None
    total_seconds: int
    entry_count: int


class TimesheetDayTotal(BaseModel):
    date: date
    total_seconds: int
    entry_count: int


class TimesheetSummaryResponse(BaseModel):
    total_seconds: int
    entry_count: int
    active_users: int
    average_seconds_per_day: float
    by_user: list[TimesheetUserTotal]
    by_day: list[TimesheetDayTotal]
