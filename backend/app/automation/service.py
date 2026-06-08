import json
from uuid import UUID

import asyncpg

from app.automation.schemas import AutomationRuleCreate, AutomationRuleUpdate
from app.exceptions import NotFoundError


def _parse_json_fields(row: dict) -> dict:
    """Parse JSON string fields in automation rule rows."""
    for field in ("trigger_config", "conditions", "actions"):
        val = row.get(field)
        if isinstance(val, str):
            try:
                row[field] = json.loads(val)
            except (json.JSONDecodeError, TypeError):
                row[field] = [] if field in ("conditions", "actions") else {}
    return row


async def list_rules(
    db: asyncpg.Connection,
    project_id: UUID,
) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT id, project_id, name, enabled, trigger_type, trigger_config,
               conditions, actions, last_run_at, run_count, created_by
        FROM automation_rules
        WHERE project_id = $1
        ORDER BY created_at
        """,
        project_id,
    )
    return [_parse_json_fields(dict(r)) for r in rows]


async def create_rule(
    db: asyncpg.Connection,
    project_id: UUID,
    data: AutomationRuleCreate,
    creator_id: UUID,
) -> dict:
    row = await db.fetchrow(
        """
        INSERT INTO automation_rules
            (project_id, name, enabled, trigger_type, trigger_config,
             conditions, actions, created_by)
        VALUES ($1, $2, true, $3, $4, $5, $6, $7)
        RETURNING id, project_id, name, enabled, trigger_type, trigger_config,
                  conditions, actions, last_run_at, run_count, created_by
        """,
        project_id,
        data.name,
        data.trigger_type,
        json.dumps(data.trigger_config),
        json.dumps(data.conditions),
        json.dumps(data.actions),
        creator_id,
    )
    return _parse_json_fields(dict(row))


async def update_rule(
    db: asyncpg.Connection,
    rule_id: UUID,
    project_id: UUID,
    data: AutomationRuleUpdate,
) -> dict:
    fields = []
    values: list = []
    idx = 1

    if data.name is not None:
        fields.append(f"name = ${idx}")
        values.append(data.name)
        idx += 1
    if data.trigger_type is not None:
        fields.append(f"trigger_type = ${idx}")
        values.append(data.trigger_type)
        idx += 1
    if data.trigger_config is not None:
        fields.append(f"trigger_config = ${idx}")
        values.append(json.dumps(data.trigger_config))
        idx += 1
    if data.conditions is not None:
        fields.append(f"conditions = ${idx}")
        values.append(json.dumps(data.conditions))
        idx += 1
    if data.actions is not None:
        fields.append(f"actions = ${idx}")
        values.append(json.dumps(data.actions))
        idx += 1

    if not fields:
        rows = await list_rules(db, project_id)
        row = next((r for r in rows if r["id"] == rule_id), None)
        if not row:
            raise NotFoundError("Automation rule")
        return row

    values.extend([rule_id, project_id])
    query = f"""
        UPDATE automation_rules
        SET {", ".join(fields)}
        WHERE id = ${idx} AND project_id = ${idx + 1}
        RETURNING id, project_id, name, enabled, trigger_type, trigger_config,
                  conditions, actions, last_run_at, run_count, created_by
    """
    row = await db.fetchrow(query, *values)
    if not row:
        raise NotFoundError("Automation rule")
    return _parse_json_fields(dict(row))


async def toggle_rule(
    db: asyncpg.Connection,
    rule_id: UUID,
    project_id: UUID,
    enabled: bool,
) -> dict:
    row = await db.fetchrow(
        """
        UPDATE automation_rules
        SET enabled = $1
        WHERE id = $2 AND project_id = $3
        RETURNING id, project_id, name, enabled, trigger_type, trigger_config,
                  conditions, actions, last_run_at, run_count, created_by
        """,
        enabled,
        rule_id,
        project_id,
    )
    if not row:
        raise NotFoundError("Automation rule")
    return _parse_json_fields(dict(row))


async def delete_rule(
    db: asyncpg.Connection,
    rule_id: UUID,
    project_id: UUID,
) -> None:
    result = await db.execute(
        "DELETE FROM automation_rules WHERE id = $1 AND project_id = $2",
        rule_id,
        project_id,
    )
    if result == "DELETE 0":
        raise NotFoundError("Automation rule")


async def list_run_log(
    db: asyncpg.Connection,
    rule_id: UUID,
    limit: int = 50,
) -> list[dict]:
    rows = await db.fetch(
        """
        SELECT id, rule_id, issue_id, status, detail, ran_at
        FROM automation_run_log
        WHERE rule_id = $1
        ORDER BY ran_at DESC
        LIMIT $2
        """,
        rule_id,
        limit,
    )
    result = []
    for row in rows:
        item = dict(row)
        if isinstance(item.get("detail"), str):
            try:
                item["detail"] = json.loads(item["detail"])
            except (json.JSONDecodeError, TypeError):
                item["detail"] = {}
        result.append(item)
    return result
