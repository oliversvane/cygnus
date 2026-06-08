from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class NotificationResponse(BaseModel):
    id: UUID
    notification_type: str
    resource_type: str | None = None
    resource_id: UUID | None = None
    title: str
    body: str | None = None
    actor_id: UUID | None = None
    workspace_id: UUID | None = None
    read_at: datetime | None = None
    created_at: datetime


class PaginatedNotifications(BaseModel):
    items: list[NotificationResponse]
    total: int
    unread_count: int


class PreferenceUpdate(BaseModel):
    enabled: bool = True
    digest_enabled: bool = False


class PreferenceResponse(BaseModel):
    user_id: UUID
    workspace_id: UUID
    channel: str
    event_type: str
    enabled: bool
    digest_enabled: bool
