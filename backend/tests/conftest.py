"""
Shared pytest fixtures.

These tests exercise pure Python — Pydantic schema validation, permission
logic, and module imports — so no live database or HTTP server is needed.
All fixtures here are synchronous; async fixtures are declared per-file where
required.
"""
import os
import sys

# Make sure the backend package root is on sys.path so that `import app.*`
# works when pytest is run from the backend/ directory.
BACKEND_DIR = os.path.dirname(os.path.dirname(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from uuid import UUID  # noqa: E402

import pytest  # noqa: E402

# ---------------------------------------------------------------------------
# Reusable UUIDs — stable values used across multiple test files
# ---------------------------------------------------------------------------

SAMPLE_UUID_1 = UUID("00000000-0000-0000-0000-000000000001")
SAMPLE_UUID_2 = UUID("00000000-0000-0000-0000-000000000002")
SAMPLE_UUID_3 = UUID("00000000-0000-0000-0000-000000000003")


@pytest.fixture
def sample_uuid():
    return SAMPLE_UUID_1


@pytest.fixture
def project_access_lead():
    """A ProjectAccess dataclass for a project lead — can configure projects."""
    from app.dependencies import ProjectAccess
    return ProjectAccess(
        project_id=SAMPLE_UUID_1,
        workspace_id=SAMPLE_UUID_2,
        user_id=SAMPLE_UUID_3,
        workspace_role="member",
        project_role="lead",
    )


@pytest.fixture
def project_access_viewer():
    """A ProjectAccess dataclass for a viewer — read-only."""
    from app.dependencies import ProjectAccess
    return ProjectAccess(
        project_id=SAMPLE_UUID_1,
        workspace_id=SAMPLE_UUID_2,
        user_id=SAMPLE_UUID_3,
        workspace_role="member",
        project_role="viewer",
    )


@pytest.fixture
def project_access_workspace_admin():
    """A ProjectAccess dataclass for a workspace admin with no explicit project role."""
    from app.dependencies import ProjectAccess
    return ProjectAccess(
        project_id=SAMPLE_UUID_1,
        workspace_id=SAMPLE_UUID_2,
        user_id=SAMPLE_UUID_3,
        workspace_role="admin",
        project_role=None,
    )


@pytest.fixture
def workspace_access_owner():
    """A WorkspaceAccess dataclass for an owner."""
    from app.dependencies import WorkspaceAccess
    return WorkspaceAccess(
        workspace_id=SAMPLE_UUID_2,
        user_id=SAMPLE_UUID_3,
        role="owner",
    )


@pytest.fixture
def workspace_access_member():
    """A WorkspaceAccess dataclass for a plain member."""
    from app.dependencies import WorkspaceAccess
    return WorkspaceAccess(
        workspace_id=SAMPLE_UUID_2,
        user_id=SAMPLE_UUID_3,
        role="member",
    )
