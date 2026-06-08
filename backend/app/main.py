import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import close_pool, get_pool
from app.middleware.auth import AuthMiddleware, warm_jwks_cache
from app.middleware.logging import LoggingMiddleware

# ---------------------------------------------------------------------------
# File logging — all errors go to backend/logs/error.log
# ---------------------------------------------------------------------------
_log_dir = Path(__file__).resolve().parent.parent / "logs"
_log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(_log_dir / "error.log"),
    ],
)
logger = logging.getLogger("cygnus")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await get_pool()
    await warm_jwks_cache()
    yield
    await close_pool()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Cygnus API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            settings.frontend_url,
            "http://localhost:5173",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(AuthMiddleware)

    # Catch-all handler so unhandled exceptions are converted to JSON *inside*
    # the CORSMiddleware scope — prevents "CORS header missing" on 500 errors.
    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled exception on %s %s: %s",
            request.method, request.url.path, exc,
            exc_info=True,
        )
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    _include_routers(app)
    return app


def _include_routers(app: FastAPI) -> None:
    from app.attachments.router import router as attachments_router
    from app.auth.router import router as auth_router
    from app.automation.router import router as automation_router
    from app.boards.router import router as boards_router
    from app.comments.router import router as comments_router
    from app.files.router import router as files_router
    from app.filters.router import router as filters_router
    from app.invites.router import router as invites_router
    from app.issues.router import router as issues_router
    from app.labels.router import router as labels_router
    from app.members.router import router as members_router
    from app.notifications.router import router as notifications_router
    from app.projects.router import router as projects_router
    from app.reports.router import router as reports_router
    from app.roadmap.router import router as roadmap_router
    from app.sprints.router import router as sprints_router
    from app.timesheets.router import router as timesheets_router
    from app.workspaces.router import router as workspaces_router

    prefix = "/api/v1"
    app.include_router(auth_router, prefix=prefix)
    app.include_router(workspaces_router, prefix=prefix)
    app.include_router(members_router, prefix=prefix)
    app.include_router(invites_router, prefix=prefix)
    app.include_router(projects_router, prefix=prefix)
    app.include_router(issues_router, prefix=prefix)
    app.include_router(labels_router, prefix=prefix)
    app.include_router(comments_router, prefix=prefix)
    app.include_router(boards_router, prefix=prefix)
    app.include_router(sprints_router, prefix=prefix)
    app.include_router(roadmap_router, prefix=prefix)
    app.include_router(reports_router, prefix=prefix)
    app.include_router(notifications_router, prefix=prefix)
    app.include_router(automation_router, prefix=prefix)
    app.include_router(filters_router, prefix=prefix)
    app.include_router(attachments_router, prefix=prefix)
    app.include_router(timesheets_router, prefix=prefix)
    app.include_router(files_router, prefix=prefix)

    @app.get("/api/v1/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/v1/client-errors")
    async def log_client_error(request: Request):
        """Receive frontend console errors and log them to the error log."""
        body = await request.json()
        client_logger = logging.getLogger("cygnus.client")
        client_logger.error(
            "CLIENT %s: %s | %s:%s\n  User-Agent: %s",
            body.get("level", "error").upper(),
            body.get("message", ""),
            body.get("source", ""),
            body.get("lineno", ""),
            request.headers.get("user-agent", ""),
        )
        if body.get("stack"):
            client_logger.error("  Stack: %s", body["stack"])
        return {"status": "ok"}


app = create_app()
