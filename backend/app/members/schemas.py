from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

VALID_ROLES = {"owner", "admin", "member", "viewer"}


class MemberResponse(BaseModel):
    user_id: UUID
    email: str
    display_name: str | None = None
    avatar_url: str | None = None
    role: str
    joined_at: datetime


class MemberUpdateRequest(BaseModel):
    role: Literal["admin", "member", "viewer"]
