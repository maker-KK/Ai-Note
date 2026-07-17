"""Notion API client (httpx) + markdown→blocks converter + schema auto-discovery.

Targets the 2025-09-03 Notion API (data sources). Schema of the Meetings/Tasks
data sources is fetched once, cached, and drives property payload construction
so we do not hard-code property names/types.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("whisper-recorder.notion")

NOTION_TOKEN = os.environ.get("NOTION_TOKEN", "")
NOTION_VERSION = os.environ.get("NOTION_VERSION", "2025-09-03")
NOTION_BASE = "https://api.notion.com/v1"
_schema_log_env = os.environ.get("NOTION_SCHEMA_LOG", "").strip()
SCHEMA_LOG: Path | None = Path(_schema_log_env) if _schema_log_env else None


def _headers() -> dict[str, str]:
    if not NOTION_TOKEN:
        raise RuntimeError("NOTION_TOKEN not set")
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


# ---------- Schema ----------

_schema_cache: dict[str, dict[str, Any]] = {}


def fetch_data_source_schema(data_source_id: str) -> dict[str, Any]:
    """GET /v1/data_sources/{id} and cache properties dict {name: {id, type, config...}}."""
    if data_source_id in _schema_cache:
        return _schema_cache[data_source_id]
    with httpx.Client(timeout=30.0) as c:
        r = c.get(f"{NOTION_BASE}/data_sources/{data_source_id}", headers=_headers())
        r.raise_for_status()
        body = r.json()
    props = body.get("properties", {}) or {}
    _schema_cache[data_source_id] = props

    # Persist a trimmed dump for debugging (optional — disabled if NOTION_SCHEMA_LOG unset).
    if SCHEMA_LOG is not None:
        try:
            SCHEMA_LOG.parent.mkdir(parents=True, exist_ok=True)
            existing = {}
            if SCHEMA_LOG.exists():
                try:
                    existing = json.loads(SCHEMA_LOG.read_text())
                except Exception:
                    existing = {}
            existing[data_source_id] = {
                name: {"id": v.get("id"), "type": v.get("type")} for name, v in props.items()
            }
            SCHEMA_LOG.write_text(json.dumps(existing, ensure_ascii=False, indent=2))
        except Exception as e:
            logger.warning("failed to write schema log: %s", e)
    return props


def find_prop(schema: dict[str, Any], *candidates: str, type_hint: str | None = None) -> tuple[str, dict[str, Any]] | None:
    """Find a property by any of the candidate display names (case-insensitive, space-insensitive).
    Optionally require a specific type."""
    norm = lambda s: re.sub(r"\s+", "", s).lower()
    wanted = {norm(c) for c in candidates}
    for name, cfg in schema.items():
        if norm(name) in wanted:
            if type_hint and cfg.get("type") != type_hint:
                continue
            return name, cfg
    # fallback: type-only match when exactly one prop of that type exists
    if type_hint:
        matches = [(n, c) for n, c in schema.items() if c.get("type") == type_hint]
        if len(matches) == 1:
            return matches[0]
    return None


def find_title_prop(schema: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    for name, cfg in schema.items():
        if cfg.get("type") == "title":
            return name, cfg
    raise RuntimeError("No title property in schema")


# ---------- Users (for PEOPLE property matching) ----------

_users_cache: list[dict[str, Any]] | None = None


def list_users() -> list[dict[str, Any]]:
    global _users_cache
    if _users_cache is not None:
        return _users_cache
    out: list[dict[str, Any]] = []
    with httpx.Client(timeout=30.0) as c:
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {"page_size": 100}
            if cursor:
                params["start_cursor"] = cursor
            r = c.get(f"{NOTION_BASE}/users", headers=_headers(), params=params)
            r.raise_for_status()
            body = r.json()
            out.extend(body.get("results", []))
            if not body.get("has_more"):
                break
            cursor = body.get("next_cursor")
    _users_cache = out
    return out


def match_people(names: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (matched_people_refs, unmatched_names)."""
    try:
        users = list_users()
    except Exception as e:
        logger.warning("users.list failed, no people matching: %s", e)
        return [], names
    by_name = {u.get("name", "").strip(): u for u in users if u.get("type") == "person"}
    matched: list[dict[str, Any]] = []
    unmatched: list[str] = []
    for raw in names:
        n = raw.strip()
        if not n:
            continue
        if n in by_name:
            matched.append({"object": "user", "id": by_name[n]["id"]})
        else:
            unmatched.append(n)
    return matched, unmatched


# ---------- Markdown → Notion blocks ----------

_INLINE_BOLD = re.compile(r"\*\*(.+?)\*\*")
_INLINE_ITALIC = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_INLINE_CODE = re.compile(r"`([^`]+)`")
_INLINE_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _rich_text(text: str) -> list[dict[str, Any]]:
    """Very small inline parser: bold, italic, code, links. Unknown markup is kept as plain."""
    if not text:
        return []
    # Tokenize sequentially. We walk the string and emit rich_text parts.
    tokens: list[dict[str, Any]] = []
    i = 0
    s = text
    while i < len(s):
        # Try each inline pattern, pick earliest match
        candidates: list[tuple[int, re.Match[str], str]] = []
        for kind, rx in (("link", _INLINE_LINK), ("bold", _INLINE_BOLD), ("italic", _INLINE_ITALIC), ("code", _INLINE_CODE)):
            m = rx.search(s, i)
            if m:
                candidates.append((m.start(), m, kind))
        if not candidates:
            tokens.append({"type": "text", "text": {"content": s[i:]}})
            break
        candidates.sort(key=lambda x: x[0])
        start, m, kind = candidates[0]
        if start > i:
            tokens.append({"type": "text", "text": {"content": s[i:start]}})
        if kind == "link":
            tokens.append(
                {
                    "type": "text",
                    "text": {"content": m.group(1), "link": {"url": m.group(2)}},
                    "annotations": {"underline": True},
                }
            )
        elif kind == "bold":
            tokens.append({"type": "text", "text": {"content": m.group(1)}, "annotations": {"bold": True}})
        elif kind == "italic":
            tokens.append({"type": "text", "text": {"content": m.group(1)}, "annotations": {"italic": True}})
        elif kind == "code":
            tokens.append({"type": "text", "text": {"content": m.group(1)}, "annotations": {"code": True}})
        i = m.end()
    # Notion caps each rich_text element at 2000 chars; split long plain texts
    out: list[dict[str, Any]] = []
    for t in tokens:
        content = t.get("text", {}).get("content", "")
        if len(content) <= 2000:
            out.append(t)
        else:
            for chunk_start in range(0, len(content), 2000):
                chunk = content[chunk_start : chunk_start + 2000]
                clone = json.loads(json.dumps(t))
                clone["text"]["content"] = chunk
                out.append(clone)
    return out


_CALLOUT_RE = re.compile(
    r'^<callout\s+icon="([^"]+)"\s+color="([^"]+)">\s*(.*?)\s*</callout>\s*$',
    re.DOTALL,
)


def _callout_block(icon: str, color: str, content: str) -> dict[str, Any]:
    return {
        "object": "block",
        "type": "callout",
        "callout": {
            "rich_text": _rich_text(content),
            "icon": {"type": "emoji", "emoji": icon},
            "color": color if color.endswith("_background") else f"{color}_background",
        },
    }


def _toggle_block(title: str, body_lines: list[str]) -> dict[str, Any]:
    children_blocks = markdown_to_blocks("\n".join(body_lines))
    return {
        "object": "block",
        "type": "toggle",
        "toggle": {"rich_text": _rich_text(title), "children": children_blocks},
    }


def markdown_to_blocks(md: str) -> list[dict[str, Any]]:
    """Convert a subset of markdown + custom tags to Notion blocks."""
    lines = md.splitlines()
    blocks: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Callout (single-line or multi-line)
        if stripped.startswith("<callout"):
            # Collect until closing </callout>
            buf = [line]
            j = i
            while "</callout>" not in buf[-1] and j + 1 < len(lines):
                j += 1
                buf.append(lines[j])
            joined = "\n".join(buf)
            m = _CALLOUT_RE.match(joined.strip())
            if m:
                icon, color, content = m.group(1), m.group(2), m.group(3)
                blocks.append(_callout_block(icon, color, content))
                i = j + 1
                continue

        # Toggle: <toggle>title\nbody...</toggle>
        if stripped.startswith("<toggle>"):
            title_part = stripped[len("<toggle>"):]
            body_lines: list[str] = []
            # Detect single-line toggle
            if title_part.endswith("</toggle>"):
                title = title_part[:-len("</toggle>")].strip()
                blocks.append(_toggle_block(title, []))
                i += 1
                continue
            title = title_part
            j = i
            while j + 1 < len(lines) and "</toggle>" not in lines[j + 1]:
                j += 1
                body_lines.append(lines[j])
            if j + 1 < len(lines):
                last = lines[j + 1]
                if last.strip() != "</toggle>":
                    body_lines.append(last.replace("</toggle>", "").rstrip())
                j += 1
            blocks.append(_toggle_block(title, body_lines))
            i = j + 1
            continue

        # Divider
        if stripped == "---":
            blocks.append({"object": "block", "type": "divider", "divider": {}})
            i += 1
            continue

        # Headings
        if stripped.startswith("### "):
            blocks.append({"object": "block", "type": "heading_3",
                           "heading_3": {"rich_text": _rich_text(stripped[4:])}})
            i += 1
            continue
        if stripped.startswith("## "):
            blocks.append({"object": "block", "type": "heading_2",
                           "heading_2": {"rich_text": _rich_text(stripped[3:])}})
            i += 1
            continue
        if stripped.startswith("# "):
            blocks.append({"object": "block", "type": "heading_1",
                           "heading_1": {"rich_text": _rich_text(stripped[2:])}})
            i += 1
            continue

        # Checkbox: - [ ] or - [x]
        m = re.match(r"^- \[( |x|X)\]\s+(.*)$", stripped)
        if m:
            checked = m.group(1).lower() == "x"
            blocks.append({
                "object": "block",
                "type": "to_do",
                "to_do": {"rich_text": _rich_text(m.group(2)), "checked": checked},
            })
            i += 1
            continue

        # Bulleted list
        if stripped.startswith("- ") or stripped.startswith("* "):
            blocks.append({
                "object": "block",
                "type": "bulleted_list_item",
                "bulleted_list_item": {"rich_text": _rich_text(stripped[2:])},
            })
            i += 1
            continue

        # Numbered list
        m = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m:
            blocks.append({
                "object": "block",
                "type": "numbered_list_item",
                "numbered_list_item": {"rich_text": _rich_text(m.group(1))},
            })
            i += 1
            continue

        # Blank line — skip
        if not stripped:
            i += 1
            continue

        # Default paragraph
        blocks.append({
            "object": "block",
            "type": "paragraph",
            "paragraph": {"rich_text": _rich_text(stripped)},
        })
        i += 1
    return blocks


def build_meeting_page_blocks(summary: dict[str, Any], meeting_note: str = "") -> list[dict[str, Any]]:
    """Build meeting page content blocks, with user notes before the AI summary."""
    blocks: list[dict[str, Any]] = []
    note = meeting_note.strip()
    if note:
        blocks.append(_callout_block("📝", "yellow_background", f"**회의 중 메모**\n{note}"))
    blocks.extend(markdown_to_blocks(summary.get("page_body_markdown", "")))
    return blocks


# ---------- Property payload builder ----------

def _build_title(schema_prop: dict[str, Any], value: str) -> dict[str, Any]:
    return {"title": _rich_text(value or "(제목 없음)")}


def _build_rich_text(value: str) -> dict[str, Any]:
    return {"rich_text": _rich_text(value or "")}


def _build_select(value: str | None) -> dict[str, Any]:
    if not value:
        return {"select": None}
    return {"select": {"name": value}}


def _build_multi_select(values: list[str]) -> dict[str, Any]:
    return {"multi_select": [{"name": v} for v in values if v]}


def _build_date(value: str | None) -> dict[str, Any]:
    if not value:
        return {"date": None}
    return {"date": {"start": value}}


def _build_number(value: int | float | None) -> dict[str, Any]:
    return {"number": value}


def _build_status(value: str | None) -> dict[str, Any]:
    if not value:
        return {"status": None}
    return {"status": {"name": value}}


def _build_people(refs: list[dict[str, Any]]) -> dict[str, Any]:
    return {"people": refs}


def _build_relation(ids: list[str]) -> dict[str, Any]:
    return {"relation": [{"id": i} for i in ids]}


def _build_url(value: str | None) -> dict[str, Any]:
    return {"url": value or None}


def build_meeting_properties(
    schema: dict[str, Any],
    meeting: dict[str, Any],
    page_id_hint: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Map meeting dict → Notion properties payload honoring schema types.

    Returns (properties, warnings).
    """
    warnings: list[str] = []
    props: dict[str, Any] = {}

    # Title
    title_name, _ = find_title_prop(schema)
    props[title_name] = _build_title({}, meeting.get("title", ""))

    # date — prefer "일시"/"일자"/"날짜"
    m = find_prop(schema, "일시", "일자", "날짜", "date", type_hint="date")
    if m:
        props[m[0]] = _build_date(meeting.get("date"))

    # meeting_type — "유형"/"회의 유형"
    m = find_prop(schema, "유형", "회의유형", "회의 유형", "type")
    if m:
        t = m[1].get("type")
        if t == "select":
            props[m[0]] = _build_select(meeting.get("meeting_type"))
        elif t == "multi_select":
            props[m[0]] = _build_multi_select([meeting.get("meeting_type")] if meeting.get("meeting_type") else [])

    # project — "프로젝트"/"project"
    m = find_prop(schema, "프로젝트", "project")
    if m:
        t = m[1].get("type")
        if t == "select":
            props[m[0]] = _build_select(meeting.get("project"))
        elif t == "multi_select":
            props[m[0]] = _build_multi_select([meeting.get("project")] if meeting.get("project") else [])

    # status — "상태"
    m = find_prop(schema, "상태", "status")
    if m:
        t = m[1].get("type")
        if t == "status":
            props[m[0]] = _build_status(meeting.get("status"))
        elif t == "select":
            props[m[0]] = _build_select(meeting.get("status"))

    # one-line summary — "한줄 요약"/"한줄요약"/"요약"
    m = find_prop(schema, "한줄 요약", "한줄요약", "요약", "summary", type_hint="rich_text")
    if m:
        props[m[0]] = _build_rich_text(meeting.get("one_line_summary", ""))

    # decisions — "결정 사항"/"결정사항"
    m = find_prop(schema, "결정 사항", "결정사항", "decisions", type_hint="rich_text")
    if m:
        props[m[0]] = _build_rich_text(meeting.get("decisions_text", ""))

    # duration — "소요시간"/"소요 시간"
    m = find_prop(schema, "소요시간", "소요 시간", "duration", type_hint="number")
    if m:
        props[m[0]] = _build_number(meeting.get("duration_minutes"))

    # input source — "입력 소스"/"입력소스"/"source"
    m = find_prop(schema, "입력 소스", "입력소스", "source")
    if m:
        t = m[1].get("type")
        src = meeting.get("input_source", "음성 업로드")
        if t == "select":
            props[m[0]] = _build_select(src)
        elif t == "rich_text":
            props[m[0]] = _build_rich_text(src)

    # participants — "참석자"
    m = find_prop(schema, "참석자", "participants")
    if m:
        t = m[1].get("type")
        names = meeting.get("participants") or []
        if t == "people":
            matched, unmatched = match_people(names)
            props[m[0]] = _build_people(matched)
            if unmatched:
                warnings.append(f"참석자 매칭 실패(유저 API에서 이름 불일치): {unmatched}")
                # also try to record unmatched in rich_text fallback if such a prop exists
                fb = find_prop(schema, "참석자 원문", "참석자원문", type_hint="rich_text")
                if fb:
                    props[fb[0]] = _build_rich_text(", ".join(unmatched))
        elif t == "multi_select":
            props[m[0]] = _build_multi_select(names)
        elif t == "rich_text":
            props[m[0]] = _build_rich_text(", ".join(names))

    return props, warnings


def build_task_properties(
    schema: dict[str, Any],
    item: dict[str, Any],
    meeting_page_id: str,
) -> dict[str, Any]:
    props: dict[str, Any] = {}
    # Title
    title_name, _ = find_title_prop(schema)
    props[title_name] = _build_title({}, item.get("task", "(제목 없음)"))

    # Description
    m = find_prop(schema, "설명", "description", "상세", type_hint="rich_text")
    if m:
        props[m[0]] = _build_rich_text(item.get("description", ""))

    # Owner (name) — people if available, else rich_text
    m = find_prop(schema, "담당", "담당자", "owner", "assignee")
    if m:
        t = m[1].get("type")
        name = item.get("owner_name")
        if t == "people" and name:
            matched, _ = match_people([name])
            props[m[0]] = _build_people(matched)
        elif t == "rich_text":
            props[m[0]] = _build_rich_text(name or "")
        elif t == "select":
            props[m[0]] = _build_select(name)

    # Due date
    m = find_prop(schema, "기한", "마감", "due", "마감일", type_hint="date")
    if m:
        props[m[0]] = _build_date(item.get("due_date"))

    # Priority
    m = find_prop(schema, "우선순위", "priority")
    if m:
        t = m[1].get("type")
        if t == "select":
            props[m[0]] = _build_select(item.get("priority"))
        elif t == "status":
            props[m[0]] = _build_status(item.get("priority"))

    # Status (new tasks default to 할 일 / Not started — leave blank if we can't match)
    # ... skip unless status field matches a known name

    # Relation to meeting — "원본 회의"/"회의"
    m = find_prop(schema, "원본 회의", "원본회의", "회의", "meeting", type_hint="relation")
    if m:
        props[m[0]] = _build_relation([meeting_page_id])

    return props


# ---------- Page create/update ----------

def _parent_data_source(data_source_id: str) -> dict[str, Any]:
    return {"type": "data_source_id", "data_source_id": data_source_id}


def create_page(
    data_source_id: str,
    properties: dict[str, Any],
    children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "parent": _parent_data_source(data_source_id),
        "properties": properties,
    }
    # Notion caps children in a single create at 100 blocks.
    first_batch = (children or [])[:100]
    rest = (children or [])[100:]
    if first_batch:
        payload["children"] = first_batch

    with httpx.Client(timeout=60.0) as c:
        r = c.post(f"{NOTION_BASE}/pages", headers=_headers(), json=payload)
        if r.status_code >= 400:
            logger.error("create_page failed: %s %s", r.status_code, r.text[:2000])
            r.raise_for_status()
        page = r.json()

    # Append remaining children in batches of 100
    if rest:
        page_id = page["id"]
        for idx in range(0, len(rest), 100):
            batch = rest[idx : idx + 100]
            with httpx.Client(timeout=60.0) as c:
                rr = c.patch(
                    f"{NOTION_BASE}/blocks/{page_id}/children",
                    headers=_headers(),
                    json={"children": batch},
                )
                if rr.status_code >= 400:
                    logger.error("append children failed: %s %s", rr.status_code, rr.text[:2000])
                    rr.raise_for_status()
    return page


def update_page_properties(page_id: str, properties: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=60.0) as c:
        r = c.patch(f"{NOTION_BASE}/pages/{page_id}", headers=_headers(), json={"properties": properties})
        r.raise_for_status()
        return r.json()


def append_children(page_id: str, children: list[dict[str, Any]]) -> None:
    for idx in range(0, len(children), 100):
        batch = children[idx : idx + 100]
        with httpx.Client(timeout=60.0) as c:
            r = c.patch(
                f"{NOTION_BASE}/blocks/{page_id}/children",
                headers=_headers(),
                json={"children": batch},
            )
            r.raise_for_status()


def delete_page(page_id: str) -> None:
    """Archive a page (Notion 'delete' = archive)."""
    with httpx.Client(timeout=30.0) as c:
        r = c.patch(f"{NOTION_BASE}/pages/{page_id}", headers=_headers(), json={"archived": True})
        r.raise_for_status()


# ---------- High-level orchestration ----------

def create_meeting_and_tasks(
    meetings_ds: str,
    tasks_ds: str,
    summary: dict[str, Any],
    existing_page_id: str | None = None,
    meeting_note: str = "",
    *,
    allow_task_creation: bool = True,
    status_override: str | None = None,
) -> dict[str, Any]:
    """Create (or update) meeting page and create child task pages.

    Returns {"meeting_page_id", "meeting_url", "task_ids", "warnings"}.
    """
    meeting = dict(summary.get("meeting", {}) or {})
    meta = summary.get("meta", {}) or {}
    meeting["status"] = (
        status_override
        if status_override is not None
        else meta.get("recommended_status") or "완료"
    )
    meeting["input_source"] = "음성 업로드"

    meetings_schema = fetch_data_source_schema(meetings_ds)
    tasks_schema = (
        fetch_data_source_schema(tasks_ds)
        if allow_task_creation is True
        else None
    )

    properties, warnings = build_meeting_properties(meetings_schema, meeting)
    blocks = build_meeting_page_blocks(summary, meeting_note=meeting_note)

    if existing_page_id:
        update_page_properties(existing_page_id, properties)
        if blocks:
            append_children(existing_page_id, blocks)
        meeting_page_id = existing_page_id
        meeting_url = f"https://www.notion.so/{existing_page_id.replace('-', '')}"
    else:
        page = create_page(meetings_ds, properties, blocks)
        meeting_page_id = page["id"]
        meeting_url = page.get("url") or f"https://www.notion.so/{meeting_page_id.replace('-', '')}"

    task_ids: list[str] = []
    action_items = (
        summary.get("action_items", []) or []
        if tasks_schema is not None
        else []
    )
    for item in action_items:
        task_props = build_task_properties(tasks_schema, item, meeting_page_id)
        try:
            t = create_page(tasks_ds, task_props, [])
            task_ids.append(t["id"])
        except Exception as e:
            logger.warning("task create failed (%s): %s", item.get("task"), e)
            warnings.append(f"Task 생성 실패: {item.get('task')} ({e})")

    return {
        "meeting_page_id": meeting_page_id,
        "meeting_url": meeting_url,
        "task_ids": task_ids,
        "warnings": warnings,
    }
