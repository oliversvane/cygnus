import html
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from app.config import settings

logger = logging.getLogger("cygnus.email")


async def send_email_smtp(
    to: str,
    subject: str,
    html_body: str,
    smtp_config: dict,
) -> bool:
    """Send an email via SMTP. Config keys: host, port, username, password, from_address, use_tls."""
    host = smtp_config.get("host", "")
    port = int(smtp_config.get("port", 587))
    username = smtp_config.get("username", "")
    password = smtp_config.get("password", "")
    from_addr = smtp_config.get("from_address", settings.email_from)
    use_tls = smtp_config.get("use_tls", True)

    if not host:
        logger.warning("SMTP host not configured, skipping email to %s", to)
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to
    msg.attach(MIMEText(html_body, "html"))

    try:
        if use_tls:
            server = smtplib.SMTP(host, port, timeout=15)
            server.starttls()
        else:
            server = smtplib.SMTP(host, port, timeout=15)

        if username and password:
            server.login(username, password)

        server.sendmail(from_addr, [to], msg.as_string())
        server.quit()
        return True
    except Exception:
        logger.exception("SMTP send failed to %s via %s:%s", to, host, port)
        return False


async def send_notification_email(
    recipient_email: str,
    notification_type: str,
    title: str,
    body: str | None,
    smtp_config: dict | None = None,
    action_url: str | None = None,
    workspace_slug: str | None = None,
) -> bool:
    """Format and send a notification email via SMTP."""
    if not smtp_config or not smtp_config.get("host"):
        logger.debug("No SMTP config provided, skipping email to %s", recipient_email)
        return False

    action_html = ""
    if action_url:
        action_html = f"""
        <p style="margin-top: 24px;">
            <a href="{action_url}"
               style="background: #5b5bd6; color: white; padding: 10px 20px;
                      text-decoration: none; border-radius: 6px; display: inline-block;">
                View in Cygnus
            </a>
        </p>
        """

    safe_title = html.escape(title)
    safe_body = html.escape(body or "")

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head><meta charset="utf-8"></head>
    <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                  max-width: 600px; margin: 0 auto; padding: 24px; color: #1a1a1a;">
        <h1 style="font-size: 20px; font-weight: 600; margin-bottom: 8px;">{safe_title}</h1>
        {f'<p style="color: #555; line-height: 1.5;">{safe_body}</p>' if body else ""}
        {action_html}
        <hr style="border: none; border-top: 1px solid #eee; margin-top: 32px;">
        <p style="color: #999; font-size: 12px; margin-top: 16px;">
            You received this because you are watching this item in Cygnus.
            <br>
            <a href="{settings.frontend_url}/ws/{workspace_slug or ''}/settings/notifications"
               style="color: #999;">Manage notification preferences</a>
        </p>
    </body>
    </html>
    """
    return await send_email_smtp(recipient_email, title, html_content, smtp_config)
