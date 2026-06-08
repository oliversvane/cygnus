from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class AutomationRuleCreate(BaseModel):
    name: str
    trigger_type: str  # e.g. "issue_created", "status_changed", "assignee_changed"
    trigger_config: dict[str, Any] = {}
    conditions: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []


class AutomationRuleUpdate(BaseModel):
    name: str | None = None
    trigger_type: str | None = None
    trigger_config: dict[str, Any] | None = None
    conditions: list[dict[str, Any]] | None = None
    actions: list[dict[str, Any]] | None = None


class AutomationRuleResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    enabled: bool
    trigger_type: str
    trigger_config: dict[str, Any] = {}
    conditions: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    last_run_at: datetime | None = None
    run_count: int = 0
    created_by: UUID | None = None


class AutomationRunLogResponse(BaseModel):
    id: UUID
    rule_id: UUID
    issue_id: UUID | None = None
    status: str  # "success" | "failure" | "skipped"
    detail: dict[str, Any] = {}
    ran_at: datetime


class ToggleRequest(BaseModel):
    enabled: bool
