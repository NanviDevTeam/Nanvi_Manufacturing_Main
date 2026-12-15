"""SMTP email delivery service for user provisioning credentials & password resets."""
from __future__ import annotations

from email.message import EmailMessage
import html
import json
import logging
import os
from pathlib import Path
import smtplib
import ssl
from typing import Any

logger = logging.getLogger("nanvi.email")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = ROOT_DIR / ".env"
SMTP_CONFIG_PATH = DATA_DIR / "smtp_config.json"


def _read_dotenv_values() -> dict[str, str]:
    """Read key=value pairs from project .env file for background SMTP config without requiring manual UI setup."""
    vals: dict[str, str] = {}
    if not ENV_FILE_PATH.is_file():
        return vals
    try:
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                v = v[1:-1]
            if k:
                vals[k] = v
    except Exception:
        pass
    return vals


def _as_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def get_smtp_config(mask_secret: bool = False) -> dict[str, Any]:
    """Load SMTP settings from environment / .env file with optional data/smtp_config.json fallback."""
    env_file_cfg = _read_dotenv_values()

    def _env(key: str) -> str:
        return str(os.getenv(key) or env_file_cfg.get(key) or "").strip()

    file_cfg: dict[str, Any] = {}
    if SMTP_CONFIG_PATH.is_file():
        try:
            file_cfg = json.loads(SMTP_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            file_cfg = {}

    user = str(_env("SMTP_USER") or file_cfg.get("smtp_user") or "").strip()
    host = str(_env("SMTP_HOST") or file_cfg.get("smtp_host") or "").strip()
    if not host and "@" in user:
        dom = user.rsplit("@", 1)[-1].lower()
        host = {
            "gmail.com": "smtp.gmail.com",
            "googlemail.com": "smtp.gmail.com",
            "outlook.com": "smtp.office365.com",
            "hotmail.com": "smtp.office365.com",
            "live.com": "smtp.office365.com",
            "yahoo.com": "smtp.mail.yahoo.com",
        }.get(dom, "")
    port_raw = _env("SMTP_PORT") or file_cfg.get("smtp_port") or 587
    try:
        port = int(port_raw)
    except (TypeError, ValueError):
        port = 587

    password = str(
        _env("SMTP_PASSWORD")
        or _env("SMTP_PASS")
        or file_cfg.get("smtp_password")
        or ""
    ).strip()
    from_email = str(_env("SMTP_FROM") or file_cfg.get("from_email") or user or "").strip()
    tls_raw = _env("SMTP_USE_TLS") if _env("SMTP_USE_TLS") != "" else file_cfg.get("use_tls")
    ssl_raw = _env("SMTP_USE_SSL") if _env("SMTP_USE_SSL") != "" else file_cfg.get("use_ssl")
    use_tls = _as_bool(tls_raw, True)
    use_ssl = _as_bool(ssl_raw, False)
    app_base_url = str(_env("APP_BASE_URL") or file_cfg.get("app_base_url") or "").strip()

    configured = bool(host and user and password)
    return {
        "smtp_host": host,
        "smtp_port": port,
        "smtp_user": user,
        "smtp_password": ("••••••••" if (mask_secret and password) else password),
        "has_password": bool(password),
        "from_email": from_email or user,
        "use_tls": use_tls,
        "use_ssl": use_ssl,
        "app_base_url": app_base_url,
        "configured": configured,
    }


def save_smtp_config(patch: dict[str, Any]) -> dict[str, Any]:
    """Persist SMTP configuration to data/smtp_config.json without clobbering stored password if masked."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cur = get_smtp_config(mask_secret=False)
    new_pw = patch.get("smtp_password")
    if new_pw is None or new_pw == "" or str(new_pw).strip("•") == "":
        effective_pw = cur.get("smtp_password", "")
    else:
        effective_pw = str(new_pw)

    try:
        port = int(patch.get("smtp_port", cur["smtp_port"]))
    except (TypeError, ValueError):
        port = 587

    cfg = {
        "smtp_host": str(patch.get("smtp_host", cur["smtp_host"]) or "").strip(),
        "smtp_port": port,
        "smtp_user": str(patch.get("smtp_user", cur["smtp_user"]) or "").strip(),
        "smtp_password": effective_pw,
        "from_email": str(patch.get("from_email", cur["from_email"]) or "").strip(),
        "use_tls": _as_bool(patch.get("use_tls"), cur["use_tls"]),
        "use_ssl": _as_bool(patch.get("use_ssl"), cur["use_ssl"]),
        "app_base_url": str(patch.get("app_base_url", cur["app_base_url"]) or "").strip(),
    }
    SMTP_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return get_smtp_config(mask_secret=True)


def send_email(to_email: str, subject: str, text_body: str, html_body: str | None = None) -> dict[str, Any]:
    """Send an email via configured SMTP server. Never claims sent unless SMTP succeeds."""
    recipient = (to_email or "").strip()
    if not recipient or "@" not in recipient:
        return {"sent": False, "configured": False, "recipient": recipient, "error": "Invalid recipient email address."}

    cfg = get_smtp_config(mask_secret=False)
    if not cfg["configured"]:
        return {
            "sent": False,
            "configured": False,
            "recipient": recipient,
            "error": "SMTP email is not configured yet. Please set SMTP_HOST, SMTP_USER, and SMTP_PASSWORD in your .env file.",
        }

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["from_email"] or cfg["smtp_user"]
    msg["To"] = recipient
    msg.set_content(text_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    try:
        ctx = ssl.create_default_context()
        if cfg["use_ssl"]:
            with smtplib.SMTP_SSL(cfg["smtp_host"], cfg["smtp_port"], timeout=15, context=ctx) as server:
                server.login(cfg["smtp_user"], cfg["smtp_password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=15) as server:
                server.ehlo()
                if cfg["use_tls"]:
                    server.starttls(context=ctx)
                    server.ehlo()
                server.login(cfg["smtp_user"], cfg["smtp_password"])
                server.send_message(msg)
        return {
            "sent": True,
            "configured": True,
            "recipient": recipient,
            "message": f"Login credentials sent to {recipient}.",
        }
    except Exception as exc:
        logger.warning("SMTP delivery failed for %s: %s", recipient, exc)
        return {
            "sent": False,
            "configured": True,
            "recipient": recipient,
            "error": f"SMTP send failed: {exc}",
        }


def send_credentials_email(
    *,
    to_email: str,
    full_name: str,
    username: str,
    password: str,
    role_label: str,
    access_summary: str,
    login_url: str = "",
    must_change_password: bool = False,
    is_reset: bool = False,
) -> dict[str, Any]:
    """Send account creation or password reset credentials to the employee's registered email."""
    cfg = get_smtp_config(mask_secret=False)
    effective_url = (login_url or cfg.get("app_base_url") or "").strip() or "Nanvi Manufacturing AI Portal (/login)"
    action_title = "Password Reset & Updated Credentials" if is_reset else "Your Nanvi Workspace Credentials"
    subject = f"Nanvi Manufacturing AI — {action_title}"
    pw_note = (
        "You will be prompted to set a new private password after your first sign-in."
        if must_change_password
        else "Please keep these credentials confidential and change your password periodically."
    )

    text_body = (
        f"Hello {full_name or username},\n\n"
        f"{'An administrator has reset your Nanvi Manufacturing AI password.' if is_reset else 'An administrator has created your Nanvi Manufacturing AI workspace account.'}\n\n"
        f"Login Portal: {effective_url}\n"
        f"Email:        {to_email}\n"
        f"Username:     {username}\n"
        f"Password:     {password}\n"
        f"Role / Tier:  {role_label}\n"
        f"Access Scope: {access_summary}\n\n"
        f"{pw_note}\n\n"
        f"Regards,\nNanvi Manufacturing AI Administration"
    )

    html_body = f"""
    <div style="font-family:Arial,Helvetica,sans-serif;max-width:580px;margin:0 auto;padding:24px;background:#f8fafc;color:#0f172a;border:1px solid #cbd5e1;border-radius:12px;">
      <h2 style="margin:0 0 8px;color:#0c6980;">Nanvi Manufacturing AI</h2>
      <p style="margin:0 0 16px;font-size:14px;color:#334155;">{html.escape(action_title)}</p>
      <p style="font-size:14px;">Hello <strong>{html.escape(full_name or username)}</strong>,</p>
      <p style="font-size:14px;line-height:1.5;">
        {'Your workspace password has been updated by an administrator.' if is_reset else 'Your dedicated, isolated Nanvi Manufacturing AI workspace account has been provisioned by an administrator.'}
      </p>
      <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin:16px 0;">
        <table style="width:100%;border-collapse:collapse;font-size:13px;">
          <tr><td style="padding:6px 0;color:#64748b;width:130px;">Login URL</td><td style="padding:6px 0;"><strong>{html.escape(effective_url)}</strong></td></tr>
          <tr><td style="padding:6px 0;color:#64748b;">Registered Email</td><td style="padding:6px 0;"><strong>{html.escape(to_email)}</strong></td></tr>
          <tr><td style="padding:6px 0;color:#64748b;">Username</td><td style="padding:6px 0;"><strong>{html.escape(username)}</strong></td></tr>
          <tr><td style="padding:6px 0;color:#64748b;">Password</td><td style="padding:6px 0;"><code style="background:#f1f5f9;padding:3px 8px;border-radius:6px;font-size:14px;">{html.escape(password)}</code></td></tr>
          <tr><td style="padding:6px 0;color:#64748b;">Role / Tier</td><td style="padding:6px 0;"><strong>{html.escape(role_label)}</strong></td></tr>
          <tr><td style="padding:6px 0;color:#64748b;">Access Scope</td><td style="padding:6px 0;">{html.escape(access_summary)}</td></tr>
        </table>
      </div>
      <p style="font-size:12px;color:#475569;">{html.escape(pw_note)}</p>
    </div>
    """
    return send_email(to_email, subject, text_body, html_body)
