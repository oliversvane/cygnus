from dataclasses import dataclass
from typing import AsyncGenerator
from uuid import UUID

import asyncpg
from fastapi import Depends, Request

from app.database import get_pool
from app.exceptions import ForbiddenError, NotFoundError, UnauthorizedError
from app.middleware.auth import UserContext


async def get_db() -> AsyncGenerator[asyncpg.Connection, None]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        yield conn


async def get_current_user(request: Request) -> UserContext:
    if not request.state.user:
        raise UnauthorizedError()
    return request.state.user


@dataclass
class WorkspaceAccess:
    workspace_id: UUID
    user_id: UUID
    role: str


async def require_workspace_member(
    workspace_slug: str,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> WorkspaceAccess:
    row = await db.fetchrow(
        """
        SELECT wm.workspace_id, wm.role
        FROM workspace_members wm
        JOIN workspaces w ON w.id = wm.workspace_id
        WHERE w.slug = $1 AND wm.user_id = $2
        """,
        workspace_slug,
        user.id,
    )
    if not row:
        raise ForbiddenError("Not a member of this workspace")
    return WorkspaceAccess(
        workspace_id=row["workspace_id"],
        user_id=user.id,
        role=row["role"],
    )


async def require_workspace_admin(
    access: WorkspaceAccess = Depends(require_workspace_member),
) -> WorkspaceAccess:
    if access.role not in ("owner", "admin"):
        raise ForbiddenError("Requires workspace admin or owner role")
    return access


async def require_workspace_owner(
    access: WorkspaceAccess = Depends(require_workspace_member),
) -> WorkspaceAccess:
    if access.role != "owner":
        raise ForbiddenError("Requires workspace owner role")
    return access


@dataclass
class ProjectAccess:
    project_id: UUID
    workspace_id: UUID
    user_id: UUID
    workspace_role: str
    project_role: str | None


async def require_project_access(
    workspace_slug: str,
    project_key: str,
    user: UserContext = Depends(get_current_user),
    db: asyncpg.Connection = Depends(get_db),
) -> ProjectAccess:
    row = await db.fetchrow(
        """
        SELECT p.id as project_id, p.workspace_id, p.privacy,
               wm.role as workspace_role,
               pm.role as project_role
        FROM projects p
        JOIN workspaces w ON w.id = p.workspace_id
        JOIN workspace_members wm ON wm.workspace_id = p.workspace_id AND wm.user_id = $3
        LEFT JOIN project_members pm ON pm.project_id = p.id AND pm.user_id = $3
        WHERE w.slug = $1 AND p.key = $2
        """,
        workspace_slug,
        project_key,
        user.id,
    )
    if not row:
        raise NotFoundError("Project")
    if (
        row["privacy"] == "private"
        and not row["project_role"]
        and row["workspace_role"] not in ("owner", "admin")
    ):
        raise ForbiddenError("Access denied to private project")
    return ProjectAccess(
        project_id=row["project_id"],
        workspace_id=row["workspace_id"],
        user_id=user.id,
        workspace_role=row["workspace_role"],
        project_role=row["project_role"],
    )


def require_project_write(
    access: ProjectAccess = Depends(require_project_access),
) -> ProjectAccess:
    if access.project_role == "viewer":
        raise ForbiddenError("Viewers cannot modify issues")
    return access


async def require_project_config(
    access: ProjectAccess = Depends(require_project_access),
) -> ProjectAccess:
    if access.project_role not in ("lead",) and access.workspace_role not in ("owner", "admin"):
        raise ForbiddenError("Only project leads or workspace admins can modify project configuration")
    return access
