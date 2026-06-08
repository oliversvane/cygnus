from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_write,
)
from app.exceptions import NotFoundError
from app.issues import schemas, service
from app.issues.activity import get_issue_activity
from app.issues.custom_fields import upsert_custom_field_value

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/issues",
    tags=["issues"],
)


async def _resolve_issue_id(
    issue_key: str,
    access: ProjectAccess,
    db: asyncpg.Connection,
) -> UUID:
    row = await db.fetchrow(
        "SELECT id FROM issues WHERE key = $1 AND project_id = $2 AND archived_at IS NULL",
        issue_key,
        access.project_id,
    )
    if not row:
        raise NotFoundError("Issue")
    return row["id"]


@router.get(
    "",
    response_model=schemas.IssueListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_issues(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=1000),
    status_id: UUID | None = Query(None),
    priority: list[str] | None = Query(None),
    assignee_id: UUID | None = Query(None),
    label_ids: list[UUID] | None = Query(None),
    sprint_id: UUID | None = Query(None),
    epic_id: UUID | None = Query(None),
    parent_key: str | None = Query(None),
    q: str | None = Query(None),
) -> schemas.IssueListResponse:
    filters = {
        "status_id": status_id,
        "priority": priority,
        "assignee_id": assignee_id,
        "label_ids": label_ids,
        "sprint_id": sprint_id,
        "epic_id": epic_id,
        "parent_key": parent_key,
        "query": q,
    }
    issues, total = await service.list_issues(
        db=db,
        project_id=access.project_id,
        filters=filters,
        page=page,
        page_size=page_size,
    )
    return schemas.IssueListResponse(
        items=[schemas.IssueResponse(**i) for i in issues],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post(
    "",
    response_model=schemas.IssueResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_issue(
    data: schemas.IssueCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.IssueResponse:
    issue = await service.create_issue(
        db=db,
        project_id=access.project_id,
        workspace_id=access.workspace_id,
        data=data,
        reporter_id=access.user_id,
    )
    return schemas.IssueResponse(**issue)


@router.get(
    "/{issue_key}",
    response_model=schemas.IssueDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_issue(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.IssueDetailResponse:
    issue = await service.get_issue(
        db=db,
        issue_key=issue_key,
        project_id=access.project_id,
    )
    return schemas.IssueDetailResponse(**issue)


@router.patch(
    "/{issue_key}",
    response_model=schemas.IssueResponse,
    status_code=status.HTTP_200_OK,
)
async def update_issue(
    issue_key: str,
    data: schemas.IssueUpdate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.IssueResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    issue = await service.update_issue(
        db=db,
        issue_id=issue_id,
        data=data,
        actor_id=access.user_id,
    )
    return schemas.IssueResponse(**issue)


@router.delete(
    "/{issue_key}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def archive_issue(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.delete_issue(db=db, issue_id=issue_id)


@router.post(
    "/{issue_key}/relations",
    response_model=schemas.RelationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_relation(
    issue_key: str,
    data: schemas.RelationCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.RelationResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    target = await db.fetchrow(
        "SELECT id FROM issues WHERE key = $1 AND workspace_id = $2 AND archived_at IS NULL",
        data.target_key,
        access.workspace_id,
    )
    if not target:
        raise NotFoundError("Target issue")
    relation = await service.add_relation(
        db=db,
        issue_id=issue_id,
        target_issue_id=target["id"],
        relation_type=data.relation_type,
        actor_id=access.user_id,
    )
    return schemas.RelationResponse(**relation)


@router.delete(
    "/{issue_key}/relations/{relation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_relation(
    issue_key: str,
    relation_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    row = await db.fetchrow(
        "SELECT id FROM issue_relations WHERE id = $1 AND source_id = $2",
        relation_id,
        issue_id,
    )
    if not row:
        raise NotFoundError("Relation")
    await service.remove_relation(db=db, relation_id=relation_id)


@router.post(
    "/{issue_key}/assignees",
    status_code=status.HTTP_200_OK,
)
async def add_assignee(
    issue_key: str,
    data: schemas.AssigneeAdd,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.add_assignee(
        db=db,
        issue_id=issue_id,
        user_id=data.user_id,
        workspace_id=access.workspace_id,
        is_primary=data.is_primary,
    )
    return {"status": "ok"}


@router.delete(
    "/{issue_key}/assignees/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_assignee(
    issue_key: str,
    user_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.remove_assignee(db=db, issue_id=issue_id, user_id=user_id)


@router.post(
    "/{issue_key}/watch",
    status_code=status.HTTP_200_OK,
)
async def watch_issue(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.watch_issue(db=db, issue_id=issue_id, user_id=access.user_id)
    return {"status": "watching"}


@router.delete(
    "/{issue_key}/watch",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def unwatch_issue(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.unwatch_issue(db=db, issue_id=issue_id, user_id=access.user_id)


@router.patch(
    "/{issue_key}/move",
    response_model=schemas.IssueResponse,
    status_code=status.HTTP_200_OK,
)
async def move_issue(
    issue_key: str,
    data: schemas.IssueMoveRequest,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.IssueResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    issue = await service.move_issue(
        db=db,
        issue_id=issue_id,
        new_status_id=data.status_id,
        new_rank=data.rank,
        actor_id=access.user_id,
    )
    return schemas.IssueResponse(**issue)


@router.get(
    "/{issue_key}/activity",
    status_code=status.HTTP_200_OK,
)
async def get_activity(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> list[dict]:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    return await get_issue_activity(db=db, issue_id=issue_id, limit=limit, offset=offset)


@router.post(
    "/{issue_key}/labels",
    status_code=status.HTTP_200_OK,
)
async def add_issue_label(
    issue_key: str,
    data: schemas.IssueLabelAdd,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.add_issue_label(db=db, issue_id=issue_id, label_id=data.label_id)
    return {"status": "ok"}


@router.delete(
    "/{issue_key}/labels/{label_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_issue_label(
    issue_key: str,
    label_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.remove_issue_label(db=db, issue_id=issue_id, label_id=label_id)


# ---------------------------------------------------------------------------
# Checklists
# ---------------------------------------------------------------------------

@router.get(
    "/{issue_key}/checklists",
    response_model=list[schemas.ChecklistResponse],
    status_code=status.HTTP_200_OK,
)
async def get_checklists(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.ChecklistResponse]:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    items = await service.get_checklists(db=db, issue_id=issue_id)
    return [schemas.ChecklistResponse(**c) for c in items]


@router.post(
    "/{issue_key}/checklists",
    response_model=schemas.ChecklistResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_checklist(
    issue_key: str,
    data: schemas.ChecklistCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ChecklistResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    cl = await service.create_checklist(db=db, issue_id=issue_id, title=data.title, position=data.position)
    return schemas.ChecklistResponse(**cl)


@router.delete(
    "/{issue_key}/checklists/{checklist_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_checklist(
    issue_key: str,
    checklist_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    row = await db.fetchrow(
        "SELECT id FROM checklists WHERE id = $1 AND issue_id = $2",
        checklist_id,
        issue_id,
    )
    if not row:
        raise NotFoundError("Checklist")
    await service.delete_checklist(db=db, checklist_id=checklist_id)


@router.post(
    "/{issue_key}/checklists/{checklist_id}/items",
    response_model=schemas.ChecklistItemResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_checklist_item(
    issue_key: str,
    checklist_id: UUID,
    data: schemas.ChecklistItemCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ChecklistItemResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    row = await db.fetchrow(
        "SELECT id FROM checklists WHERE id = $1 AND issue_id = $2",
        checklist_id,
        issue_id,
    )
    if not row:
        raise NotFoundError("Checklist")
    item = await service.add_checklist_item(db=db, checklist_id=checklist_id, text=data.text, position=data.position)
    return schemas.ChecklistItemResponse(**item)


@router.patch(
    "/{issue_key}/checklists/{checklist_id}/items/{item_id}",
    response_model=schemas.ChecklistItemResponse,
    status_code=status.HTTP_200_OK,
)
async def update_checklist_item(
    issue_key: str,
    checklist_id: UUID,
    item_id: UUID,
    data: schemas.ChecklistItemUpdate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.ChecklistItemResponse:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    checklist_row = await db.fetchrow(
        "SELECT id FROM checklists WHERE id = $1 AND issue_id = $2",
        checklist_id,
        issue_id,
    )
    if not checklist_row:
        raise NotFoundError("Checklist")
    item_row = await db.fetchrow(
        "SELECT id FROM checklist_items WHERE id = $1 AND checklist_id = $2",
        item_id,
        checklist_id,
    )
    if not item_row:
        raise NotFoundError("Checklist item")
    item = await service.update_checklist_item(
        db=db, item_id=item_id,
        text=data.text, checked=data.checked, position=data.position,
    )
    return schemas.ChecklistItemResponse(**item)


@router.delete(
    "/{issue_key}/checklists/{checklist_id}/items/{item_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_checklist_item(
    issue_key: str,
    checklist_id: UUID,
    item_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    checklist_row = await db.fetchrow(
        "SELECT id FROM checklists WHERE id = $1 AND issue_id = $2",
        checklist_id,
        issue_id,
    )
    if not checklist_row:
        raise NotFoundError("Checklist")
    item_row = await db.fetchrow(
        "SELECT id FROM checklist_items WHERE id = $1 AND checklist_id = $2",
        item_id,
        checklist_id,
    )
    if not item_row:
        raise NotFoundError("Checklist item")
    await service.delete_checklist_item(db=db, item_id=item_id)


@router.get(
    "/{issue_key}/watching",
    status_code=status.HTTP_200_OK,
)
async def check_watching(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    issue_id = await _resolve_issue_id(issue_key, access, db)
    watching = await service.is_watching(db=db, issue_id=issue_id, user_id=access.user_id)
    return {"watching": watching}


# ---------------------------------------------------------------------------
# Custom field value
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Worklogs
# ---------------------------------------------------------------------------

@router.get(
    "/{issue_key}/worklogs",
    response_model=list[schemas.WorklogResponse],
    status_code=status.HTTP_200_OK,
)
async def list_worklogs(
    issue_key: str,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.WorklogResponse]:
    """List all worklogs for an issue."""
    issue_id = await _resolve_issue_id(issue_key, access, db)
    rows = await service.list_worklogs(db=db, issue_id=issue_id)
    return [schemas.WorklogResponse(**r) for r in rows]


@router.post(
    "/{issue_key}/worklogs",
    response_model=schemas.WorklogResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_worklog(
    issue_key: str,
    data: schemas.WorklogCreate,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.WorklogResponse:
    """Log time against an issue."""
    issue_id = await _resolve_issue_id(issue_key, access, db)
    row = await service.create_worklog(
        db=db,
        issue_id=issue_id,
        user_id=access.user_id,
        duration_seconds=data.duration_seconds,
        description=data.description,
        logged_at=data.logged_at,
    )
    return schemas.WorklogResponse(**row)


@router.delete(
    "/{issue_key}/worklogs/{worklog_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_worklog(
    issue_key: str,
    worklog_id: UUID,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    """Delete a worklog entry."""
    issue_id = await _resolve_issue_id(issue_key, access, db)
    await service.delete_worklog(db=db, issue_id=issue_id, worklog_id=worklog_id)


# ---------------------------------------------------------------------------
# Custom field value
# ---------------------------------------------------------------------------

@router.put(
    "/{issue_key}/custom-fields/{field_id}",
    status_code=status.HTTP_200_OK,
)
async def set_custom_field_value(
    issue_key: str,
    field_id: UUID,
    data: schemas.CustomFieldValueSet,
    access: ProjectAccess = Depends(require_project_write),
    db: asyncpg.Connection = Depends(get_db),
) -> dict:
    """Set a custom field value on an issue."""
    issue_id = await _resolve_issue_id(issue_key, access, db)

    # Look up the field_type from custom_field_definitions
    field_row = await db.fetchrow(
        "SELECT field_type FROM custom_field_definitions WHERE id = $1 AND project_id = $2",
        field_id,
        access.project_id,
    )
    if not field_row:
        raise NotFoundError("Custom field")

    await upsert_custom_field_value(
        db=db,
        issue_id=issue_id,
        field_id=field_id,
        value=data.value,
        field_type=field_row["field_type"],
    )
    return {"status": "ok"}
