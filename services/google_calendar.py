"""Google Calendar OAuth and event helpers for AI note context.

The app uses a local OAuth "Desktop app" client. Missing credentials should not
break the recorder; status endpoints surface setup guidance to the UI instead.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger("whisper-recorder.google_calendar")

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
try:
    LOCAL_TZ = ZoneInfo(os.environ.get("APP_TIMEZONE", "Asia/Seoul"))
except Exception:
    LOCAL_TZ = timezone(timedelta(hours=9), name="KST")

_login_proc: subprocess.Popen | None = None


def _calendar_account() -> str:
    return os.environ.get("GOOGLE_CALENDAR_ACCOUNT", "songkangki.sinsungcns@gmail.com")


def _calendar_id() -> str:
    return os.environ.get("GOOGLE_CALENDAR_ID", "primary")


def _client_secret_file() -> Path:
    return Path(
        os.environ.get(
            "GOOGLE_CLIENT_SECRET_FILE",
            str(Path(__file__).resolve().parents[1] / "google-client-secret.json"),
        )
    )


def _token_file() -> Path:
    return Path(
        os.environ.get(
            "GOOGLE_TOKEN_FILE",
            str(Path(__file__).resolve().parents[1] / ".google-calendar-token.json"),
        )
    )


def _import_google_modules() -> tuple[Any, Any, Any, Any]:
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as e:
        raise RuntimeError(f"Google Calendar 패키지 설치 필요: {e}") from e
    return Request, Credentials, InstalledAppFlow, build


def _save_credentials(creds: Any) -> None:
    token_path = _token_file()
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")


def _load_credentials() -> Any | None:
    Request, Credentials, _, _ = _import_google_modules()
    token_path = _token_file()
    if not token_path.exists():
        return None

    creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        _save_credentials(creds)
    if not creds or not creds.valid:
        return None
    return creds


def _build_service() -> Any:
    _, _, _, build = _import_google_modules()
    creds = _load_credentials()
    if not creds:
        raise RuntimeError("Google Calendar 로그인이 필요합니다")
    return build("calendar", "v3", credentials=creds, cache_discovery=False)


def get_status() -> dict[str, Any]:
    """Return a UI-friendly connection status without raising setup errors."""
    global _login_proc
    account = _calendar_account()
    client_secret = _client_secret_file()
    token_path = _token_file()
    login_in_progress = bool(_login_proc and _login_proc.poll() is None)

    try:
        _import_google_modules()
    except Exception as e:
        return {
            "available": False,
            "configured": False,
            "logged_in": False,
            "login_in_progress": login_in_progress,
            "account": account,
            "calendar_id": _calendar_id(),
            "label": str(e),
        }

    if not client_secret.exists():
        return {
            "available": True,
            "configured": False,
            "logged_in": False,
            "login_in_progress": login_in_progress,
            "account": account,
            "calendar_id": _calendar_id(),
            "client_secret_file": str(client_secret),
            "label": "Google OAuth 파일 필요",
        }

    if not token_path.exists():
        return {
            "available": True,
            "configured": True,
            "logged_in": False,
            "login_in_progress": login_in_progress,
            "account": account,
            "calendar_id": _calendar_id(),
            "label": "Google Calendar 로그인 필요",
        }

    try:
        _load_credentials()
    except Exception as e:
        logger.warning("calendar token check failed: %s", e)
        return {
            "available": True,
            "configured": True,
            "logged_in": False,
            "login_in_progress": login_in_progress,
            "account": account,
            "calendar_id": _calendar_id(),
            "label": f"Google 연결 확인 실패: {e}",
        }

    return {
        "available": True,
        "configured": True,
        "logged_in": True,
        "login_in_progress": login_in_progress,
        "account": account,
        "calendar_id": _calendar_id(),
        "label": "Google Calendar 연결됨",
    }


def start_login() -> dict[str, Any]:
    """Start a detached OAuth worker that opens the local browser."""
    global _login_proc
    status = get_status()
    if not status.get("available"):
        raise RuntimeError(status.get("label") or "Google Calendar 사용 불가")
    if not status.get("configured"):
        raise RuntimeError(f"OAuth 파일이 없습니다: {_client_secret_file()}")
    if _login_proc and _login_proc.poll() is None:
        return {
            "started": False,
            "pid": _login_proc.pid,
            "message": "이미 Google 로그인 진행 중입니다. 브라우저에서 인증을 완료해주세요.",
        }

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )

    script = Path(__file__).resolve()
    _login_proc = subprocess.Popen(
        [sys.executable, str(script), "login"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )
    logger.info("google calendar login spawned pid=%s", _login_proc.pid)
    return {
        "started": True,
        "pid": _login_proc.pid,
        "message": "브라우저에서 Google Calendar 연결을 완료해주세요.",
    }


def run_login_flow() -> None:
    """Worker entry point used by start_login()."""
    _, _, InstalledAppFlow, _ = _import_google_modules()
    client_secret = _client_secret_file()
    if not client_secret.exists():
        raise RuntimeError(f"OAuth 파일이 없습니다: {client_secret}")

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES)
    creds = flow.run_local_server(
        host="127.0.0.1",
        port=0,
        open_browser=True,
        access_type="offline",
        prompt="consent",
    )
    _save_credentials(creds)
    logger.info("google calendar token saved to %s", _token_file())


def _now() -> datetime:
    return datetime.now(LOCAL_TZ)


def _parse_event_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    if "T" not in raw:
        d = date.fromisoformat(raw)
        return datetime.combine(d, time.min, tzinfo=LOCAL_TZ)
    value = raw.replace("Z", "+00:00")
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LOCAL_TZ)
    return dt.astimezone(LOCAL_TZ)


def _event_time_value(event: dict[str, Any], key: str) -> tuple[str | None, bool]:
    value = (event.get(key) or {}).get("dateTime")
    if value:
        return value, False
    return (event.get(key) or {}).get("date"), True


def _format_dt(dt: datetime | None) -> str:
    if not dt:
        return ""
    return dt.strftime("%Y-%m-%d %H:%M")


def _event_attendees(event: dict[str, Any]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for attendee in event.get("attendees", []) or []:
        if attendee.get("resource"):
            continue
        value = (attendee.get("displayName") or attendee.get("email") or "").strip()
        if value and value not in seen:
            seen.add(value)
            names.append(value)
    if not names:
        organizer = event.get("organizer") or {}
        value = (organizer.get("displayName") or organizer.get("email") or "").strip()
        if value:
            names.append(value)
    return names


def _build_prior_context(event: dict[str, Any], start_dt: datetime | None, end_dt: datetime | None) -> str:
    attendees = _event_attendees(event)
    parts = [
        "Google Calendar 일정 정보",
        f"제목: {event.get('summary') or '(제목 없음)'}",
        f"시간: {_format_dt(start_dt)} ~ {_format_dt(end_dt)}",
    ]
    if event.get("location"):
        parts.append(f"장소: {event.get('location')}")
    if attendees:
        parts.append("참석자: " + ", ".join(attendees))
    description = (event.get("description") or "").strip()
    if description:
        parts.append("일정 설명:\n" + description[:4000])
    return "\n".join(parts)


def normalize_event(event: dict[str, Any], calendar_id: str | None = None) -> dict[str, Any]:
    start_raw, start_all_day = _event_time_value(event, "start")
    end_raw, end_all_day = _event_time_value(event, "end")
    start_dt = _parse_event_datetime(start_raw)
    end_dt = _parse_event_datetime(end_raw)
    attendees = _event_attendees(event)
    return {
        "id": event.get("id"),
        "calendar_id": calendar_id or _calendar_id(),
        "title": event.get("summary") or "(제목 없음)",
        "start": start_dt.isoformat() if start_dt else None,
        "end": end_dt.isoformat() if end_dt else None,
        "start_label": _format_dt(start_dt),
        "end_label": _format_dt(end_dt),
        "date": start_dt.date().isoformat() if start_dt else "",
        "all_day": bool(start_all_day or end_all_day),
        "location": event.get("location") or "",
        "html_link": event.get("htmlLink") or "",
        "description": event.get("description") or "",
        "participants": attendees,
        "prior_context": _build_prior_context(event, start_dt, end_dt),
    }


def get_current_event(
    lookback_minutes: int = 45,
    lookahead_minutes: int = 180,
) -> dict[str, Any]:
    """Find the current meeting, falling back to the next upcoming event."""
    calendar_id = _calendar_id()
    service = _build_service()
    now = _now()
    time_min = (now - timedelta(minutes=lookback_minutes)).isoformat()
    time_max = (now + timedelta(minutes=lookahead_minutes)).isoformat()

    body = (
        service.events()
        .list(
            calendarId=calendar_id,
            timeMin=time_min,
            timeMax=time_max,
            singleEvents=True,
            orderBy="startTime",
            maxResults=20,
        )
        .execute()
    )
    raw_events = [
        e
        for e in body.get("items", []) or []
        if e.get("status") != "cancelled"
    ]
    events = [normalize_event(e, calendar_id) for e in raw_events]
    timed_events = [e for e in events if not e.get("all_day") and e.get("start")]

    def as_dt(value: str | None) -> datetime | None:
        return datetime.fromisoformat(value) if value else None

    current: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []
    current_slop = timedelta(minutes=10)
    for event in timed_events:
        start_dt = as_dt(event.get("start"))
        end_dt = as_dt(event.get("end"))
        if not start_dt:
            continue
        if end_dt and start_dt <= now + current_slop and end_dt >= now - current_slop:
            current.append(event)
        elif start_dt >= now - current_slop:
            upcoming.append(event)

    selected = None
    reason = ""
    if current:
        selected = sorted(current, key=lambda e: e.get("start") or "", reverse=True)[0]
        reason = "current"
    elif upcoming:
        selected = sorted(upcoming, key=lambda e: e.get("start") or "")[0]
        reason = "upcoming"

    return {
        "ok": True,
        "account": _calendar_account(),
        "calendar_id": calendar_id,
        "event": selected,
        "reason": reason,
        "candidates": timed_events[:5],
    }


def append_meeting_link(
    calendar_id: str,
    event_id: str,
    meeting_url: str,
    meeting_title: str | None = None,
) -> dict[str, Any]:
    """Append the Notion meeting link to a Calendar event description."""
    if not calendar_id or not event_id:
        return {"updated": False, "message": "캘린더 일정이 선택되지 않았습니다"}
    if not meeting_url:
        return {"updated": False, "message": "Notion 회의록 URL이 없습니다"}

    service = _build_service()
    event = service.events().get(calendarId=calendar_id, eventId=event_id).execute()
    description = event.get("description") or ""
    if meeting_url in description:
        return {"updated": False, "message": "캘린더에 이미 같은 회의록 링크가 있습니다"}

    stamp = _now().strftime("%Y-%m-%d %H:%M")
    title_line = f"제목: {meeting_title}\n" if meeting_title else ""
    section = (
        "\n\n---\n"
        "AI노트 회의록\n"
        f"{title_line}"
        f"Notion: {meeting_url}\n"
        f"기록: {stamp}\n"
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", description).rstrip()
    new_description = f"{cleaned}{section}" if cleaned else section.strip()
    service.events().patch(
        calendarId=calendar_id,
        eventId=event_id,
        body={"description": new_description},
    ).execute()
    return {"updated": True, "message": "Google Calendar 일정에 회의록 링크를 기록했습니다"}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "login":
        run_login_flow()
    else:
        print(json.dumps(get_status(), ensure_ascii=False))
