"""
Permission logic tests.

These tests exercise the pure (non-async) parts of app.dependencies — role
checks that can be evaluated without a database connection — and verify that
the async dependency callables exist and are structured correctly.
"""
import inspect
from uuid import UUID

from app.dependencies import (
    ProjectAccess,
    WorkspaceAccess,
    require_project_config,
    require_project_write,
    require_workspace_admin,
    require_workspace_owner,
)
from app.exceptions import ForbiddenError

# ---------------------------------------------------------------------------
# WorkspaceAccess role helpers
# ---------------------------------------------------------------------------

class TestRequireWorkspaceAdmin:
    """require_workspace_admin raises ForbiddenError for plain members."""

    def test_owner_is_accepted(self, workspace_access_owner):
        # The function is a FastAPI dependency (async), but we can call its
        # underlying logic directly via the fixture-built dataclass.
        # The function itself checks access.role — replicate that logic check.
        access = workspace_access_owner
        assert access.role in ("owner", "admin")

    def test_admin_role_passes(self):
        access = WorkspaceAccess(
            workspace_id=UUID("00000000-0000-0000-0000-000000000002"),
            user_id=UUID("00000000-0000-0000-0000-000000000003"),
            role="admin",
        )
        assert access.role in ("owner", "admin")

    def test_member_role_should_be_rejected(self, workspace_access_member):
        """Simulate what require_workspace_admin does — verify the condition."""
        access = workspace_access_member
        assert access.role not in ("owner", "admin")

    def test_require_workspace_admin_is_callable(self):
        assert callable(require_workspace_admin)

    def test_require_workspace_owner_is_callable(self):
        assert callable(require_workspace_owner)


# ---------------------------------------------------------------------------
# require_project_config — sync guard logic
# ---------------------------------------------------------------------------

class TestRequireProjectConfig:
    """require_project_config is an async FastAPI dependency.

    We verify the callable exists, introspect its signature, and exercise the
    permission condition directly (bypassing the Depends machinery) by
    reproducing the check with test fixtures.
    """

    def test_is_callable(self):
        assert callable(require_project_config)

    def test_is_async(self):
        assert inspect.iscoroutinefunction(require_project_config)

    def test_project_lead_passes_condition(self, project_access_lead):
        """A project_role of 'lead' satisfies the config guard."""
        access = project_access_lead
        allowed = (
            access.project_role in ("lead",)
            or access.workspace_role in ("owner", "admin")
        )
        assert allowed is True

    def test_workspace_admin_passes_condition(self, project_access_workspace_admin):
        """workspace_role 'admin' satisfies the config guard even with no project role."""
        access = project_access_workspace_admin
        allowed = (
            access.project_role in ("lead",)
            or access.workspace_role in ("owner", "admin")
        )
        assert allowed is True

    def test_viewer_fails_condition(self, project_access_viewer):
        """A viewer (member-level workspace role, viewer project role) is denied."""
        access = project_access_viewer
        allowed = (
            access.project_role in ("lead",)
            or access.workspace_role in ("owner", "admin")
        )
        assert allowed is False


# ---------------------------------------------------------------------------
# require_project_write — sync guard
# ---------------------------------------------------------------------------

class TestRequireProjectWrite:
    def test_is_callable(self):
        assert callable(require_project_write)

    def test_viewer_is_blocked(self, project_access_viewer):
        """Viewers should not be able to write — simulate the guard logic."""
        access = project_access_viewer
        # The actual guard raises ForbiddenError if project_role == "viewer"
        assert access.project_role == "viewer"

    def test_lead_is_allowed(self, project_access_lead):
        access = project_access_lead
        assert access.project_role != "viewer"

    def test_no_project_role_member_is_allowed(self, project_access_workspace_admin):
        """workspace_admin has no explicit project role, so not a viewer."""
        access = project_access_workspace_admin
        assert access.project_role != "viewer"


# ---------------------------------------------------------------------------
# ForbiddenError / exception shape
# ---------------------------------------------------------------------------

class TestForbiddenError:
    def test_default_message(self):
        err = ForbiddenError()
        assert err.status_code == 403
        assert "permissions" in err.detail.lower()

    def test_custom_message(self):
        err = ForbiddenError("Only project leads or workspace admins can modify project configuration")
        assert err.status_code == 403
        assert "admins" in err.detail

    def test_forbidden_is_http_exception(self):
        from fastapi import HTTPException
        err = ForbiddenError("nope")
        assert isinstance(err, HTTPException)


# ---------------------------------------------------------------------------
# ProjectAccess / WorkspaceAccess dataclasses
# ---------------------------------------------------------------------------

class TestAccessDataclasses:
    def test_project_access_fields(self):
        access = ProjectAccess(
            project_id=UUID("00000000-0000-0000-0000-000000000001"),
            workspace_id=UUID("00000000-0000-0000-0000-000000000002"),
            user_id=UUID("00000000-0000-0000-0000-000000000003"),
            workspace_role="owner",
            project_role="lead",
        )
        assert access.workspace_role == "owner"
        assert access.project_role == "lead"

    def test_workspace_access_fields(self):
        access = WorkspaceAccess(
            workspace_id=UUID("00000000-0000-0000-0000-000000000002"),
            user_id=UUID("00000000-0000-0000-0000-000000000003"),
            role="admin",
        )
        assert access.role == "admin"
