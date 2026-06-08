from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query, status

from app.automation import schemas, service
from app.dependencies import (
    ProjectAccess,
    get_db,
    require_project_access,
    require_project_config,
)

router = APIRouter(
    prefix="/workspaces/{workspace_slug}/projects/{project_key}/automation",
    tags=["automation"],
)


@router.get(
    "/rules",
    response_model=list[schemas.AutomationRuleResponse],
    status_code=status.HTTP_200_OK,
)
async def list_rules(
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
) -> list[schemas.AutomationRuleResponse]:
    rules = await service.list_rules(db=db, project_id=access.project_id)
    return [schemas.AutomationRuleResponse(**r) for r in rules]


@router.post(
    "/rules",
    response_model=schemas.AutomationRuleResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_rule(
    data: schemas.AutomationRuleCreate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.AutomationRuleResponse:
    rule = await service.create_rule(
        db=db,
        project_id=access.project_id,
        data=data,
        creator_id=access.user_id,
    )
    return schemas.AutomationRuleResponse(**rule)


@router.patch(
    "/rules/{rule_id}",
    response_model=schemas.AutomationRuleResponse,
    status_code=status.HTTP_200_OK,
)
async def update_rule(
    rule_id: UUID,
    data: schemas.AutomationRuleUpdate,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.AutomationRuleResponse:
    rule = await service.update_rule(
        db=db,
        rule_id=rule_id,
        project_id=access.project_id,
        data=data,
    )
    return schemas.AutomationRuleResponse(**rule)


@router.patch(
    "/rules/{rule_id}/toggle",
    response_model=schemas.AutomationRuleResponse,
    status_code=status.HTTP_200_OK,
)
async def toggle_rule(
    rule_id: UUID,
    data: schemas.ToggleRequest,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> schemas.AutomationRuleResponse:
    rule = await service.toggle_rule(
        db=db,
        rule_id=rule_id,
        project_id=access.project_id,
        enabled=data.enabled,
    )
    return schemas.AutomationRuleResponse(**rule)


@router.delete(
    "/rules/{rule_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_rule(
    rule_id: UUID,
    access: ProjectAccess = Depends(require_project_config),
    db: asyncpg.Connection = Depends(get_db),
) -> None:
    await service.delete_rule(
        db=db,
        rule_id=rule_id,
        project_id=access.project_id,
    )


@router.get(
    "/rules/{rule_id}/logs",
    response_model=list[schemas.AutomationRunLogResponse],
    status_code=status.HTTP_200_OK,
)
async def get_run_logs(
    rule_id: UUID,
    access: ProjectAccess = Depends(require_project_access),
    db: asyncpg.Connection = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
) -> list[schemas.AutomationRunLogResponse]:
    logs = await service.list_run_log(db=db, rule_id=rule_id, limit=limit)
    return [schemas.AutomationRunLogResponse(**lg) for lg in logs]
