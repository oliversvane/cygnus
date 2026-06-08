from dataclasses import dataclass
from uuid import UUID

import httpx
from jose import JWTError, jwt
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.config import settings

# ---------------------------------------------------------------------------
# JWKS cache — populated once on first use (or at startup via warm_jwks_cache)
# ---------------------------------------------------------------------------
_jwks_keys: list[dict] = []


async def warm_jwks_cache() -> None:
    """Fetch the Supabase JWKS and cache the public keys.

    Called from the FastAPI lifespan so ES256 tokens can be verified
    without a round-trip on the hot path.
    """
    global _jwks_keys
    try:
        url = f"{settings.supabase_url}/auth/v1/.well-known/jwks.json"
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            _jwks_keys = resp.json().get("keys", [])
    except Exception:
        # Non-fatal — HS256 fallback still works; ES256 will fail gracefully.
        _jwks_keys = []


def _decode_with_jwks(token: str) -> dict | None:
    """Try each cached JWKS key until one verifies the token."""
    for key_data in _jwks_keys:
        try:
            payload = jwt.decode(
                token,
                key_data,
                algorithms=[key_data.get("alg", "ES256")],
                options={"verify_aud": False},
            )
            if not _verify_issuer(payload):
                continue
            return payload
        except (JWTError, Exception):
            continue
    return None


def _decode_with_secret(token: str) -> dict | None:
    """Fall back to HS256 verification using the shared JWT secret."""
    if not settings.supabase_jwt_secret:
        return None
    try:
        payload = jwt.decode(
            token,
            settings.supabase_jwt_secret,
            algorithms=["HS256"],
            options={"verify_aud": False},
        )
        if not _verify_issuer(payload):
            return None
        return payload
    except (JWTError, Exception):
        return None


def _verify_issuer(payload: dict) -> bool:
    """Check the token issuer against known Supabase issuers."""
    iss = payload.get("iss", "")
    # Build allowed issuer set:
    # - The configured SUPABASE_URL with /auth/v1
    # - Same but with localhost/127.0.0.1 swapped (Supabase CLI inconsistency)
    # - "supabase-demo" (local CLI dev tokens signed with the demo secret)
    base = settings.supabase_url.rstrip("/")
    allowed = {
        f"{base}/auth/v1",
        "supabase-demo",
    }
    # Handle localhost vs 127.0.0.1 mismatch
    if "localhost" in base:
        allowed.add(f"{base.replace('localhost', '127.0.0.1')}/auth/v1")
    elif "127.0.0.1" in base:
        allowed.add(f"{base.replace('127.0.0.1', 'localhost')}/auth/v1")
    return iss in allowed


@dataclass
class UserContext:
    id: UUID
    email: str
    role: str = "authenticated"


class AuthMiddleware(BaseHTTPMiddleware):
    EXEMPT_PATHS = {"/api/v1/health", "/docs", "/openapi.json", "/redoc"}

    async def dispatch(self, request: Request, call_next) -> Response:
        request.state.user = None

        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            payload = _decode_with_jwks(token) or _decode_with_secret(token)
            if payload:
                try:
                    request.state.user = UserContext(
                        id=UUID(payload["sub"]),
                        email=payload.get("email", ""),
                        role=payload.get("role", "authenticated"),
                    )
                except (KeyError, ValueError):
                    pass

        return await call_next(request)
