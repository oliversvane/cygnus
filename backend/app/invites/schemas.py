from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, EmailStr


class InviteCreate(BaseModel):
    email: EmailStr
    role: Literal["admin", "member", "viewer"] = "member"


class InviteResponse(BaseModel):
    id: UUID
    email: str
    role: str
    token: str
    expires_at: datetime | None = None
    accepted_at: datetime | None = None
    created_at: datetime


class InvitePreview(BaseModel):
    workspace_name: str
    workspace_slug: str
    inviter_email: str
    role: str
    email: str
