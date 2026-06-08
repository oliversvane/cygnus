"""
Schema validation tests.

Exercises Pydantic model accept/reject behaviour without touching the database.
"""
from datetime import date, datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError as PydanticValidationError

# ---------------------------------------------------------------------------
# IssueCreate
# ---------------------------------------------------------------------------

class TestIssueCreate:
    def test_valid_minimal(self):
        """Only title is required; all other fields default gracefully."""
        from app.issues.schemas import IssueCreate
        issue = IssueCreate(title="Fix login bug")
        assert issue.title == "Fix login bug"
        assert issue.assignee_ids == []
        assert issue.label_ids == []
        assert issue.priority is None

    def test_valid_full(self):
        """All optional fields are accepted when provided."""
        from app.issues.schemas import IssueCreate
        uid = uuid4()
        issue = IssueCreate(
            title="Implement dark mode",
            priority="high",
            severity="major",
            estimate_points=3.0,
            assignee_ids=[uid],
            label_ids=[uid],
            due_date=date(2026, 6, 1),
        )
        assert issue.priority == "high"
        assert len(issue.assignee_ids) == 1
        assert issue.due_date == date(2026, 6, 1)

    def test_missing_title_raises(self):
        """title is a required field; omitting it must raise ValidationError."""
        from app.issues.schemas import IssueCreate
        with pytest.raises(PydanticValidationError) as exc_info:
            IssueCreate()
        errors = exc_info.value.errors()
        field_names = [e["loc"][0] for e in errors]
        assert "title" in field_names

    def test_empty_title_is_accepted(self):
        """Pydantic does not enforce non-empty strings by default."""
        from app.issues.schemas import IssueCreate
        issue = IssueCreate(title="")
        assert issue.title == ""

    def test_description_accepts_dict(self):
        """description is a rich-text dict (Tiptap/ProseMirror JSON)."""
        from app.issues.schemas import IssueCreate
        doc = {"type": "doc", "content": [{"type": "paragraph", "text": "hello"}]}
        issue = IssueCreate(title="Docs test", description=doc)
        assert issue.description["type"] == "doc"

    def test_invalid_uuid_in_assignee_ids(self):
        from app.issues.schemas import IssueCreate
        with pytest.raises(PydanticValidationError):
            IssueCreate(title="Bad UUIDs", assignee_ids=["not-a-uuid"])


# ---------------------------------------------------------------------------
# IssueUpdate — model_fields_set tracking
# ---------------------------------------------------------------------------

class TestIssueUpdate:
    def test_empty_update_has_no_fields_set(self):
        """An IssueUpdate() with no arguments has an empty model_fields_set."""
        from app.issues.schemas import IssueUpdate
        update = IssueUpdate()
        assert update.model_fields_set == set()

    def test_partial_update_tracks_explicit_fields(self):
        """Only the supplied fields appear in model_fields_set."""
        from app.issues.schemas import IssueUpdate
        update = IssueUpdate(title="New title", priority="low")
        assert "title" in update.model_fields_set
        assert "priority" in update.model_fields_set
        assert "status_id" not in update.model_fields_set

    def test_explicit_none_is_tracked(self):
        """Setting a field to None explicitly marks it as set."""
        from app.issues.schemas import IssueUpdate
        update = IssueUpdate(priority=None)
        assert "priority" in update.model_fields_set

    def test_all_fields_optional(self):
        """Every field in IssueUpdate is optional — full object with no args is fine."""
        from app.issues.schemas import IssueUpdate
        update = IssueUpdate()
        assert update.title is None
        assert update.status_id is None
        assert update.estimate_points is None

    def test_estimate_time_accepts_int(self):
        from app.issues.schemas import IssueUpdate
        update = IssueUpdate(estimate_time=7200)
        assert update.estimate_time == 7200
        assert "estimate_time" in update.model_fields_set


# ---------------------------------------------------------------------------
# TimesheetEntry
# ---------------------------------------------------------------------------

class TestTimesheetEntry:
    def _valid_entry_data(self):
        return {
            "id": uuid4(),
            "issue_id": uuid4(),
            "issue_key": "CYG-42",
            "issue_title": "Investigate memory leak",
            "user_id": uuid4(),
            "user_email": "alice@example.com",
            "duration_seconds": 3600,
            "logged_at": date(2026, 4, 10),
            "created_at": datetime(2026, 4, 10, 9, 0, 0, tzinfo=timezone.utc),
        }

    def test_valid_entry(self):
        from app.timesheets.schemas import TimesheetEntry
        entry = TimesheetEntry(**self._valid_entry_data())
        assert entry.duration_seconds == 3600
        assert entry.can_delete is False  # default

    def test_can_delete_defaults_false(self):
        from app.timesheets.schemas import TimesheetEntry
        entry = TimesheetEntry(**self._valid_entry_data())
        assert entry.can_delete is False

    def test_can_delete_explicit_true(self):
        from app.timesheets.schemas import TimesheetEntry
        data = self._valid_entry_data()
        data["can_delete"] = True
        entry = TimesheetEntry(**data)
        assert entry.can_delete is True

    def test_missing_required_fields_raises(self):
        from app.timesheets.schemas import TimesheetEntry
        with pytest.raises(PydanticValidationError):
            TimesheetEntry(issue_key="CYG-1")  # missing most required fields

    def test_optional_display_name(self):
        from app.timesheets.schemas import TimesheetEntry
        data = self._valid_entry_data()
        data["user_display_name"] = "Alice Smith"
        entry = TimesheetEntry(**data)
        assert entry.user_display_name == "Alice Smith"


# ---------------------------------------------------------------------------
# StatusCreate — category field
# ---------------------------------------------------------------------------

class TestStatusCreate:
    def test_valid_default_category(self):
        from app.projects.schemas import StatusCreate
        status = StatusCreate(name="Backlog")
        assert status.category == "todo"
        assert status.color == "#6B7280"
        assert status.position == 0

    def test_valid_in_progress_category(self):
        from app.projects.schemas import StatusCreate
        status = StatusCreate(name="In Progress", category="in_progress")
        assert status.category == "in_progress"

    def test_valid_done_category(self):
        from app.projects.schemas import StatusCreate
        status = StatusCreate(name="Done", category="done")
        assert status.category == "done"

    def test_valid_cancelled_category(self):
        from app.projects.schemas import StatusCreate
        status = StatusCreate(name="Won't Fix", category="cancelled", color="#FF0000")
        assert status.category == "cancelled"
        assert status.color == "#FF0000"

    def test_name_required(self):
        from app.projects.schemas import StatusCreate
        with pytest.raises(PydanticValidationError):
            StatusCreate()


# ---------------------------------------------------------------------------
# CustomFieldCreate — field_type validation
# ---------------------------------------------------------------------------

class TestCustomFieldCreate:
    def test_text_field_type(self):
        from app.projects.schemas import CustomFieldCreate
        cf = CustomFieldCreate(name="Notes", field_type="text")
        assert cf.field_type == "text"
        assert cf.position == 0
        assert cf.config is None

    def test_number_field_type(self):
        from app.projects.schemas import CustomFieldCreate
        cf = CustomFieldCreate(name="Story Points", field_type="number", position=1)
        assert cf.field_type == "number"
        assert cf.position == 1

    def test_select_field_type_with_config(self):
        from app.projects.schemas import CustomFieldCreate
        config = {"options": ["Low", "Medium", "High"]}
        cf = CustomFieldCreate(name="Priority Override", field_type="select", config=config)
        assert cf.config == config

    def test_missing_name_raises(self):
        from app.projects.schemas import CustomFieldCreate
        with pytest.raises(PydanticValidationError):
            CustomFieldCreate(field_type="text")

    def test_missing_field_type_raises(self):
        from app.projects.schemas import CustomFieldCreate
        with pytest.raises(PydanticValidationError):
            CustomFieldCreate(name="No Type")


# ---------------------------------------------------------------------------
# ProjectCreate — key validator
# ---------------------------------------------------------------------------

class TestProjectCreate:
    def test_key_is_uppercased(self):
        from app.projects.schemas import ProjectCreate
        project = ProjectCreate(name="My Project", key="myp")
        assert project.key == "MYP"

    def test_valid_key(self):
        from app.projects.schemas import ProjectCreate
        project = ProjectCreate(name="Backend", key="BACK")
        assert project.key == "BACK"

    def test_key_too_short_raises(self):
        from app.projects.schemas import ProjectCreate
        with pytest.raises(PydanticValidationError):
            ProjectCreate(name="X", key="A")  # single char — needs at least 2

    def test_key_too_long_raises(self):
        from app.projects.schemas import ProjectCreate
        with pytest.raises(PydanticValidationError):
            ProjectCreate(name="X", key="TOOLONGKEY123")  # > 10 chars

    def test_key_starting_with_digit_raises(self):
        from app.projects.schemas import ProjectCreate
        with pytest.raises(PydanticValidationError):
            ProjectCreate(name="X", key="1ABC")

    def test_privacy_defaults_public(self):
        from app.projects.schemas import ProjectCreate
        project = ProjectCreate(name="Public Project", key="PUB")
        assert project.privacy == "public"

    def test_privacy_private_accepted(self):
        from app.projects.schemas import ProjectCreate
        project = ProjectCreate(name="Secret", key="SEC", privacy="private")
        assert project.privacy == "private"

    def test_privacy_invalid_value_raises(self):
        from app.projects.schemas import ProjectCreate
        with pytest.raises(PydanticValidationError):
            ProjectCreate(name="X", key="BAD", privacy="secret")  # not a valid Literal
