from uuid import UUID

from pydantic import BaseModel


class InviteAcceptRequest(BaseModel):
    token: str


class WorkspaceRef(BaseModel):
    id: UUID
    slug: str
    name: str


class AuthResponse(BaseModel):
    user_id: UUID
    email: str
    workspace_ids: list[WorkspaceRef]


class UserProfile(BaseModel):
    id: UUID
    email: str
    display_name: str | None = None
    avatar_url: str | None = None


class ProfileUpdate(BaseModel):
    display_name: str | None = None
    avatar_url: str | None = None
