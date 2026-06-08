from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class ReactionInfo(BaseModel):
    emoji: str
    user_id: UUID
    count: int = 1


class CommentCreate(BaseModel):
    body: dict  # ProseMirror / TipTap JSON document
    parent_id: UUID | None = None


class CommentUpdate(BaseModel):
    body: dict


class CommentResponse(BaseModel):
    id: UUID
    issue_id: UUID
    author_id: UUID
    author_email: str
    author_display_name: str | None = None
    author_avatar_url: str | None = None
    body: dict
    parent_id: UUID | None = None
    edited_at: datetime | None = None
    deleted_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    reactions: list[ReactionInfo] = []
