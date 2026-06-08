"""
Import smoke tests.

Verifies that every application module can be imported without raising an
exception. This catches circular imports, missing __init__ files, typos in
module-level code, and bad default configuration values before any request
is served.

No database, network, or event loop is required — pure import-time checks.
"""
import importlib

import pytest

# Each entry is the fully-qualified module name as a string.
APP_MODULES = [
    # Core
    "app.config",
    "app.exceptions",
    "app.database",
    "app.dependencies",
    # Middleware
    "app.middleware.auth",
    "app.middleware.logging",
    # Issues
    "app.issues.schemas",
    "app.issues.router",
    "app.issues.service",
    "app.issues.activity",
    "app.issues.custom_fields",
    # Timesheets
    "app.timesheets.schemas",
    "app.timesheets.router",
    "app.timesheets.service",
    # Projects
    "app.projects.schemas",
    "app.projects.router",
    "app.projects.service",
    # Workspaces
    "app.workspaces.schemas",
    "app.workspaces.router",
    "app.workspaces.service",
    # Members
    "app.members.schemas",
    "app.members.router",
    "app.members.service",
    # Auth
    "app.auth.schemas",
    "app.auth.router",
    "app.auth.service",
    # Comments
    "app.comments.schemas",
    "app.comments.router",
    "app.comments.service",
    # Labels
    "app.labels.schemas",
    "app.labels.router",
    "app.labels.service",
    # Boards
    "app.boards.schemas",
    "app.boards.router",
    "app.boards.service",
    # Sprints
    "app.sprints.schemas",
    "app.sprints.router",
    "app.sprints.service",
    # Notifications
    "app.notifications.schemas",
    "app.notifications.router",
    "app.notifications.service",
    "app.notifications.email",
    # Automation
    "app.automation.schemas",
    "app.automation.router",
    "app.automation.service",
    "app.automation.engine",
    # Filters
    "app.filters.schemas",
    "app.filters.router",
    "app.filters.service",
    # Invites
    "app.invites.schemas",
    "app.invites.router",
    "app.invites.service",
    # Attachments
    "app.attachments.schemas",
    "app.attachments.router",
    "app.attachments.service",
    # Reports
    "app.reports.schemas",
    "app.reports.router",
    "app.reports.service",
    # Roadmap
    "app.roadmap.schemas",
    "app.roadmap.router",
    "app.roadmap.service",
    # Realtime
    "app.realtime.events",
    # Worker
    "app.worker",
    # Top-level app — last because it calls create_app() at module level
    "app.main",
]


@pytest.mark.parametrize("module_name", APP_MODULES)
def test_module_imports(module_name):
    """Each app module must be importable without raising any exception."""
    # Use importlib so pytest parameterization produces a clear failure message
    # that names the offending module.
    importlib.import_module(module_name)


def test_all_modules_import():
    """Bulk convenience: import everything in one shot (complementary to the
    parametrized test above — useful for a quick `pytest -k test_all` check).
    """
    for name in APP_MODULES:
        importlib.import_module(name)
