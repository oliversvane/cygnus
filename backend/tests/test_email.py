"""
Email notification tests.

Verifies that send_notification_email correctly HTML-escapes user-controlled
content (title and body) before embedding it in the email template.

send_email_smtp makes a real SMTP connection, so we patch it to avoid
network access and capture the html_body that would be sent.
"""
from unittest.mock import patch

import pytest

# A dummy SMTP config so the mailer doesn't short-circuit
DUMMY_SMTP = {
    "host": "smtp.test.local", "port": 587,
    "username": "", "password": "",
    "from_address": "test@test.local", "use_tls": False,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _render_notification(
    title: str,
    body: str | None = None,
    action_url: str | None = None,
) -> str:
    """Call send_notification_email with send_email_smtp patched out.

    Returns the html_body string that would have been passed to send_email_smtp.
    """
    captured: dict = {}

    async def _fake_send(to, subject, html_body, smtp_config):
        captured["html_body"] = html_body
        return True

    with patch("app.notifications.email.send_email_smtp", side_effect=_fake_send):
        from app.notifications.email import send_notification_email
        await send_notification_email(
            recipient_email="test@example.com",
            notification_type="issue_assigned",
            title=title,
            body=body,
            smtp_config=DUMMY_SMTP,
            action_url=action_url,
        )

    return captured.get("html_body", "")


# ---------------------------------------------------------------------------
# XSS / HTML-injection tests
# ---------------------------------------------------------------------------

class TestHtmlEscaping:
    @pytest.mark.asyncio
    async def test_title_xss_payload_is_escaped(self):
        payload = '<script>alert("xss")</script>'
        html_body = await _render_notification(title=payload)
        assert "<script>" not in html_body
        assert "&lt;script&gt;" in html_body

    @pytest.mark.asyncio
    async def test_body_xss_payload_is_escaped(self):
        payload = '<img src=x onerror=alert(1)>'
        html_body = await _render_notification(title="Safe title", body=payload)
        assert "<img" not in html_body
        assert "&lt;img" in html_body

    @pytest.mark.asyncio
    async def test_title_ampersand_is_escaped(self):
        html_body = await _render_notification(title="Tom & Jerry")
        assert "Tom &amp; Jerry" in html_body

    @pytest.mark.asyncio
    async def test_body_quotes_are_escaped(self):
        html_body = await _render_notification(title="Safe", body='Say "hello"')
        assert '"hello"' not in html_body
        assert "&quot;hello&quot;" in html_body

    @pytest.mark.asyncio
    async def test_plain_text_title_passes_through(self):
        html_body = await _render_notification(title="Issue created: CYG-101")
        assert "Issue created: CYG-101" in html_body

    @pytest.mark.asyncio
    async def test_none_body_renders_without_error(self):
        html_body = await _render_notification(title="No body notification", body=None)
        assert "<!DOCTYPE html>" in html_body
        assert "No body notification" in html_body

    @pytest.mark.asyncio
    async def test_action_url_included(self):
        html_body = await _render_notification(
            title="A thing happened",
            body="Go check it out",
            action_url="https://app.cygnus.dev/ws/proj/issues/CYG-5",
        )
        assert "View in Cygnus" in html_body
        assert "https://app.cygnus.dev/ws/proj/issues/CYG-5" in html_body

    @pytest.mark.asyncio
    async def test_action_url_omitted_when_none(self):
        html_body = await _render_notification(title="Silent event", body="No link needed")
        assert "View in Cygnus" not in html_body

    @pytest.mark.asyncio
    async def test_unicode_title_preserved(self):
        html_body = await _render_notification(title="Ångström läkemedel 🚀")
        assert "Ångström" in html_body


# ---------------------------------------------------------------------------
# send_notification_email behavior
# ---------------------------------------------------------------------------

class TestSendBehaviour:
    @pytest.mark.asyncio
    async def test_returns_false_when_smtp_fails(self):
        async def _failing_send(to, subject, html_body, smtp_config):
            return False

        with patch("app.notifications.email.send_email_smtp", side_effect=_failing_send):
            from app.notifications.email import send_notification_email
            result = await send_notification_email(
                recipient_email="bob@example.com",
                notification_type="mention",
                title="You were mentioned",
                body="In a comment",
                smtp_config=DUMMY_SMTP,
            )
        assert result is False

    @pytest.mark.asyncio
    async def test_returns_true_on_success(self):
        async def _ok_send(to, subject, html_body, smtp_config):
            return True

        with patch("app.notifications.email.send_email_smtp", side_effect=_ok_send):
            from app.notifications.email import send_notification_email
            result = await send_notification_email(
                recipient_email="carol@example.com",
                notification_type="issue_resolved",
                title="Issue resolved",
                body=None,
                smtp_config=DUMMY_SMTP,
            )
        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_when_no_smtp_config(self):
        from app.notifications.email import send_notification_email
        result = await send_notification_email(
            recipient_email="dave@example.com",
            notification_type="test",
            title="No SMTP",
            body=None,
            smtp_config=None,
        )
        assert result is False
