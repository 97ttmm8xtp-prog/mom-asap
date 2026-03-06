import smtplib
import ssl
import os
import certifi
from dotenv import load_dotenv
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Dict, Optional
import logging

from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────
# SMTP_HOST, PORT, FROM_NAME are stable — fine to read at module level.
# SMTP_USER and SMTP_PASSWORD are intentionally read inside each function
# so that load_dotenv() has already run before they are accessed.
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
FROM_NAME = os.getenv("FROM_NAME", "Asap MOM.MY")


def _connect():
    user     = os.getenv("SMTP_USER", "")
    password = os.getenv("SMTP_PASSWORD", "")
    # Use certifi CA bundle — fixes SSL error on macOS where Python
    # does not use the system certificate store by default.
    ctx    = ssl.create_default_context(cafile=certifi.where())
    server = smtplib.SMTP(SMTP_HOST, SMTP_PORT)
    server.ehlo()
    server.starttls(context=ctx)
    server.login(user, password)
    return server, user


def _base_style():
    return """
    <style>
      body { font-family: 'Segoe UI', sans-serif; background:#f8f7f4; margin:0; padding:0; }
      .wrap { max-width:600px; margin:32px auto; background:#fff; border:1px solid #e2ddd6; border-radius:8px; overflow:hidden; }
      .header { background:#1a1916; padding:24px 32px; }
      .header h1 { color:#fff; font-size:18px; margin:0; letter-spacing:-0.02em; }
      .header span { color:#d4522a; }
      .header p { color:rgba(255,255,255,0.4); font-size:11px; margin:4px 0 0; letter-spacing:0.1em; text-transform:uppercase; }
      .body { padding:28px 32px; }
      .section { margin-bottom:24px; }
      .sec-title { font-size:11px; text-transform:uppercase; letter-spacing:0.15em; color:#9a9488; margin-bottom:10px; font-weight:600; }
      .summary-item { display:flex; gap:10px; margin-bottom:8px; font-size:14px; color:#1a1916; line-height:1.6; }
      .bullet { color:#d4522a; font-weight:700; flex-shrink:0; }
      .decision { background:#f0f4ff; border-left:3px solid #2a5298; padding:8px 12px; margin-bottom:6px; font-size:14px; border-radius:0 4px 4px 0; }
      .risk { background:#fff8f0; border-left:3px solid #b5451b; padding:8px 12px; margin-bottom:6px; font-size:14px; border-radius:0 4px 4px 0; }
      table { width:100%; border-collapse:collapse; font-size:13px; }
      th { background:#f8f7f4; padding:8px 10px; text-align:left; font-size:10px; text-transform:uppercase; letter-spacing:0.1em; color:#9a9488; border-bottom:1px solid #e2ddd6; }
      td { padding:8px 10px; border-bottom:1px solid #e2ddd6; color:#1a1916; }
      .owner { background:#2a5298; color:#fff; font-size:10px; padding:2px 6px; border-radius:3px; }
      .pending { background:#f0f4ff; color:#2a5298; font-size:10px; padding:2px 6px; border-radius:3px; }
      .footer { background:#f8f7f4; padding:16px 32px; font-size:11px; color:#9a9488; border-top:1px solid #e2ddd6; }
    </style>
    """


def send_mom_email(
    to_emails: List[str],
    meeting_id: str,
    meeting_date: str,
    attendees: List[str],
    summary: List[str],
    decisions: List[Dict],
    action_items: List[Dict],
    risks: List[Dict],
    department: str = ""
) -> Dict:
    """Send full MOM to all recipients."""
    dept_tag = f" [{department}]" if department else ""
    if not os.getenv("SMTP_USER") or not os.getenv("SMTP_PASSWORD"):
        logger.warning("SMTP credentials not configured.")
        return {"status": "skipped", "reason": "SMTP not configured"}

    summary_html = "".join([
        f'<div class="summary-item"><span class="bullet">→</span><span>{s}</span></div>'
        for s in summary
    ]) or "<p style='color:#9a9488;font-size:13px'>No summary available.</p>"

    decisions_html = "".join([
        f'<div class="decision">{d["text"]}</div>'
        for d in decisions
    ]) or "<p style='color:#9a9488;font-size:13px'>No decisions recorded.</p>"

    if action_items:
        rows = "".join([
            f"""<tr>
                <td>{a['task']}</td>
                <td><span class="owner">{a.get('owner') or 'TBD'}</span></td>
                <td>{a.get('due_date') or 'TBD'}</td>
                <td><span class="pending">{a.get('status', 'Pending')}</span></td>
            </tr>"""
            for a in action_items
        ])
        actions_html = f"""
        <table>
          <thead><tr><th>Task</th><th>Owner</th><th>Due</th><th>Status</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>"""
    else:
        actions_html = "<p style='color:#9a9488;font-size:13px'>No action items.</p>"

    risks_html = "".join([
        f'<div class="risk">⚠ {r["text"]}</div>'
        for r in risks
    ]) or "<p style='color:#9a9488;font-size:13px'>No risks identified.</p>"

    html = f"""<!DOCTYPE html><html><head>{_base_style()}</head><body>
    <div class="wrap">
      <div class="header">
        <h1>Asap MOM<span>.</span>MY</h1>
        <p>Minutes of Meeting — {meeting_id} — {meeting_date or 'N/A'}</p>
      </div>
      <div class="body">
        <div class="section">
          <div class="sec-title">Attendees</div>
          <p style="font-size:13px;color:#1a1916">{', '.join(attendees) if attendees else 'N/A'}</p>
        </div>
        <div class="section">
          <div class="sec-title">Meeting Summary</div>
          {summary_html}
        </div>
        <div class="section">
          <div class="sec-title">Decisions Made</div>
          {decisions_html}
        </div>
        <div class="section">
          <div class="sec-title">Action Items</div>
          {actions_html}
        </div>
        <div class="section">
          <div class="sec-title">Risks &amp; Open Questions</div>
          {risks_html}
        </div>
      </div>
      <div class="footer">Generated by Asap MOM.MY · Do not reply to this email.</div>
    </div>
    </body></html>"""

    try:
        server, user = _connect()
        sent, failed = [], []
        try:
            for email in to_emails:
                msg = MIMEMultipart("alternative")
                msg["Subject"] = f"MOM: {meeting_id} — {meeting_date or 'N/A'}"
                msg["From"]    = f"{FROM_NAME} <{user}>"
                msg["To"]      = email
                msg.attach(MIMEText(html, "html"))
                try:
                    server.sendmail(user, email, msg.as_string())
                    sent.append(email)
                except Exception as e:
                    logger.error(f"Failed to send to {email}: {e}")
                    failed.append(email)
        finally:
            server.quit()
        return {"status": "ok", "sent": sent, "failed": failed}
    except Exception as e:
        logger.error(f"SMTP connection failed: {e}")
        return {"status": "error", "reason": str(e)}


def send_checklist_email(
    to_email: str,
    owner_name: str,
    meeting_id: str,
    meeting_date: str,
    tasks: List[Dict],
    department: str = ""
) -> Dict:
    """Send personal checklist email to assignee."""
    dept_tag = f" [{department}]" if department else ""
    if not os.getenv("SMTP_USER") or not os.getenv("SMTP_PASSWORD"):
        return {"status": "skipped", "reason": "SMTP not configured"}

    tasks_html = "".join([
        f"""<tr>
            <td style="width:24px;text-align:center">
              <div style="width:16px;height:16px;border:2px solid #2a5298;border-radius:3px;display:inline-block"></div>
            </td>
            <td style="padding:10px 8px;font-size:14px">{t['task']}</td>
            <td style="padding:10px 8px;font-size:12px;color:#9a9488">{t.get('due_date') or 'TBD'}</td>
        </tr>"""
        for t in tasks
    ])

    html = f"""<!DOCTYPE html><html><head>{_base_style()}
    <style>
      .checklist-title {{ font-size:22px; font-weight:800; color:#1a1916; margin-bottom:4px; }}
      .checklist-sub {{ font-size:12px; color:#9a9488; margin-bottom:24px; }}
      .task-table {{ width:100%; border-collapse:collapse; }}
      .task-table tr {{ border-bottom:1px solid #e2ddd6; }}
      .task-table tr:last-child {{ border-bottom:none; }}
    </style>
    </head><body>
    <div class="wrap">
      <div class="header">
        <h1>Asap MOM<span>.</span>MY</h1>
        <p>Your Action Items — {meeting_id} — {meeting_date or 'N/A'}</p>
      </div>
      <div class="body">
        <div class="checklist-title">Hi {owner_name},</div>
        <div class="checklist-sub">You have been assigned the following tasks from the meeting.</div>
        <table class="task-table">
          <thead>
            <tr style="background:#f8f7f4">
              <th style="width:30px"></th>
              <th style="text-align:left;padding:8px;font-size:10px;letter-spacing:0.1em;text-transform:uppercase;color:#9a9488">Task</th>
              <th style="text-align:left;padding:8px;font-size:10px;letter-spacing:0.1em;text-transform:uppercase;color:#9a9488">Due</th>
            </tr>
          </thead>
          <tbody>{tasks_html}</tbody>
        </table>
        <p style="margin-top:20px;font-size:12px;color:#9a9488">
          Please complete these tasks by the due dates. Reply to this email if you have any questions.
        </p>
      </div>
      <div class="footer">Generated by Asap MOM.MY · {meeting_id}</div>
    </div>
    </body></html>"""

    try:
        server, user = _connect()
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"✅ Your Action Items — {meeting_id}"
            msg["From"]    = f"{FROM_NAME} <{user}>"
            msg["To"]      = to_email
            msg.attach(MIMEText(html, "html"))
            server.sendmail(user, to_email, msg.as_string())
        finally:
            server.quit()
        return {"status": "ok", "sent": to_email}
    except Exception as e:
        logger.error(f"Checklist email failed for {to_email}: {e}")
        return {"status": "error", "reason": str(e)}


def test_smtp_connection() -> dict:
    """Test SMTP connectivity — called by /health endpoint."""
    try:
        server, user = _connect()
        try:
            server.quit()
        except Exception:
            pass
        return {"status": "ok", "user": user}
    except Exception as e:
        return {"status": "error", "reason": str(e)}