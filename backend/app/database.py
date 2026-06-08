import json

import asyncpg

from app.config import settings

_pool: asyncpg.Pool | None = None


def _json_encoder(value: object) -> str:
    """Encode a Python object to a JSON string for asyncpg JSONB columns.

    Service code sometimes passes already-serialised strings (json.dumps output).
    Pass them through as-is to avoid double-encoding.
    """
    if isinstance(value, str):
        return value
    return json.dumps(value)


def _json_decoder(value: str) -> object:
    return json.loads(value)


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register JSON/JSONB codecs so asyncpg decodes these columns to Python objects."""
    for pg_type in ("json", "jsonb"):
        await conn.set_type_codec(
            pg_type,
            encoder=_json_encoder,
            decoder=_json_decoder,
            schema="pg_catalog",
        )


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
        _pool = await asyncpg.create_pool(dsn, min_size=2, max_size=20, init=_init_connection)
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
