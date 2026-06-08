from typing import Any
from uuid import UUID

import asyncpg


async def get_issue_custom_fields(
    db: asyncpg.Connection,
    issue_id: UUID,
) -> dict[str, Any]:
    """Return a dict mapping field_id -> typed value for all set custom fields."""
    rows = await db.fetch(
        """
        SELECT icfv.field_id,
               cfd.field_type,
               icfv.value_text,
               icfv.value_number,
               icfv.value_date,
               icfv.value_user_id,
               icfv.value_json,
               cfd.name as field_name
        FROM issue_custom_field_values icfv
        JOIN custom_field_definitions cfd ON cfd.id = icfv.field_id
        WHERE icfv.issue_id = $1
        """,
        issue_id,
    )

    result: dict[str, Any] = {}
    for row in rows:
        field_type = row["field_type"]
        field_id = str(row["field_id"])
        if field_type == "text":
            result[field_id] = row["value_text"]
        elif field_type == "number":
            result[field_id] = row["value_number"]
        elif field_type == "date":
            result[field_id] = row["value_date"]
        elif field_type == "user":
            result[field_id] = str(row["value_user_id"]) if row["value_user_id"] else None
        elif field_type in ("select", "multi_select", "json"):
            result[field_id] = row["value_json"]
        else:
            result[field_id] = row["value_text"]
    return result


async def upsert_custom_field_value(
    db: asyncpg.Connection,
    issue_id: UUID,
    field_id: UUID,
    value: Any,
    field_type: str,
) -> None:
    """Insert or update a custom field value, routing to the correct typed column."""
    value_text = None
    value_number = None
    value_date = None
    value_user_id = None
    value_json = None

    if field_type == "text":
        value_text = str(value) if value is not None else None
    elif field_type == "number":
        value_number = float(value) if value is not None else None
    elif field_type == "date":
        value_date = value
    elif field_type == "user":
        value_user_id = UUID(str(value)) if value is not None else None
    elif field_type in ("select", "multi_select", "json"):
        value_json = value
    else:
        value_text = str(value) if value is not None else None

    await db.execute(
        """
        INSERT INTO issue_custom_field_values
            (issue_id, field_id, value_text, value_number, value_date, value_user_id, value_json)
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        ON CONFLICT (issue_id, field_id)
        DO UPDATE SET
            value_text = EXCLUDED.value_text,
            value_number = EXCLUDED.value_number,
            value_date = EXCLUDED.value_date,
            value_user_id = EXCLUDED.value_user_id,
            value_json = EXCLUDED.value_json
        """,
        issue_id,
        field_id,
        value_text,
        value_number,
        value_date,
        value_user_id,
        value_json,
    )
