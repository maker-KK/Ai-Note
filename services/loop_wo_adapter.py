"""Convert safe action_items into draft Work Orders."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from services.loop_classifier import classify_machine_executable
from services.loop_hashing import content_sha256, normalize_body
from services.loop_models import RouteDecision
from services.loop_sovereignty import normalize_data_class, route_sovereignty


DEFAULT_FORBIDDEN = ("cmd:*", "egress:*", "path:.env*", "path:**/.env*")


@dataclass(frozen=True)
class WorkOrderDraft:
    frontmatter: dict[str, Any]
    body: str

    @property
    def content_sha256(self) -> str:
        return str(self.frontmatter["content_sha256"])

    @property
    def title(self) -> str:
        return str(self.frontmatter["title"])

    def to_markdown(self) -> str:
        return f"---\n{render_yaml(self.frontmatter)}---\n\n{normalize_body(self.body)}"


def _field(mapping: Mapping[str, Any], *names: str) -> str:
    for name in names:
        value = mapping.get(name)
        if value is not None:
            return str(value).strip()
    return ""


def _safe_slug(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9가-힣_-]+", "-", value).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:60] or fallback


def _json_scalar(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def render_yaml(value: Any, indent: int = 0) -> str:
    spaces = " " * indent
    if isinstance(value, Mapping):
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, Mapping) and not item:
                lines.append(f"{spaces}{key}: {{}}")
                continue
            if isinstance(item, (list, tuple)) and not item:
                lines.append(f"{spaces}{key}: []")
                continue
            if isinstance(item, (Mapping, list, tuple)):
                lines.append(f"{spaces}{key}:")
                lines.append(render_yaml(item, indent + 2).rstrip())
            else:
                lines.append(f"{spaces}{key}: {_json_scalar(item)}")
        return "\n".join(lines) + "\n"
    if isinstance(value, (list, tuple)):
        lines = []
        for item in value:
            if isinstance(item, Mapping):
                lines.append(f"{spaces}-")
                lines.append(render_yaml(item, indent + 2).rstrip())
            else:
                lines.append(f"{spaces}- {_json_scalar(item)}")
        return "\n".join(lines) + ("\n" if lines else "")
    return f"{spaces}{_json_scalar(value)}\n"


def build_work_order_body(action_item: Mapping[str, Any], meeting_ctx: Mapping[str, Any]) -> str:
    safe_meeting_keys = ("title", "meeting_title", "date", "started_at", "participants", "meeting_url")
    meeting_lines = []
    for key in safe_meeting_keys:
        value = meeting_ctx.get(key)
        if value:
            meeting_lines.append(f"- {key}: {value}")

    lines = [
        "## Discover Context",
        "",
        f"- task: {_field(action_item, 'task', 'title')}",
        f"- owner: {_field(action_item, 'owner_name', 'owner') or 'automation'}",
        f"- due_date: {_field(action_item, 'due_date', 'due') or 'unspecified'}",
        f"- priority: {_field(action_item, 'priority') or 'normal'}",
    ]
    description = _field(action_item, "description", "details")
    if description:
        lines.extend(["", "## Source Description", "", description])
    if meeting_lines:
        lines.extend(["", "## Meeting Metadata", "", *meeting_lines])
    lines.extend(
        [
            "",
            "## Safety Notes",
            "",
            "- This is a draft Work Order only.",
            "- Full transcript and raw prompt content are intentionally omitted.",
            "- Execution requires a separate approval and executor layer.",
        ]
    )
    return "\n".join(lines)


def default_brakes() -> dict[str, Any]:
    return {
        "max_chain_hops": 1,
        "timeout_seconds": 900,
        "token_budget": 200000,
        "usd_budget": 1.5,
        "hard_cap": {
            "max_output_tokens": 200000,
            "wall_clock_seconds": 900,
            "memory_mb": 1024,
        },
    }


def default_done_criteria(decision: RouteDecision) -> list[dict[str, Any]]:
    if decision.template_id == "build_report":
        return [{"kind": "file_exists", "target": "reports/<generated-report>.md", "human_gate": False}]
    if decision.template_id == "create_document":
        return [{"kind": "file_exists", "target": "docs/<generated-document>.md", "human_gate": False}]
    if decision.template_id == "run_registered_check":
        return [{"kind": "test_command_passes", "target": decision.params.get("check_id", "registered-check"), "human_gate": False}]
    return [{"kind": "regex_in_output", "target": "completed", "human_gate": False}]


def adapt_action_item_to_wo(
    action_item: Mapping[str, Any],
    meeting_ctx: Mapping[str, Any],
    run_id: str,
    meta: Mapping[str, Any] | None = None,
    *,
    decision: RouteDecision | None = None,
    data_class: str | None = None,
) -> WorkOrderDraft | None:
    route = decision or classify_machine_executable(action_item, meta)
    if not route.is_executable:
        return None

    title = _field(action_item, "task", "title")
    index = action_item.get("index", 0)
    normalized_data_class = normalize_data_class(data_class or meeting_ctx.get("data_class"))
    sovereignty = route_sovereignty(normalized_data_class)
    body = build_work_order_body(action_item, meeting_ctx)
    frontmatter = {
        "run_id": run_id,
        "source": "meeting_action_item",
        "source_ref": f"meeting/{run_id}#action[{index}]",
        "title": title,
        "risk_level": route.risk_level,
        "data_class": normalized_data_class,
        "allowed_scope": route.allowed_scope(),
        "forbidden": sorted(set(DEFAULT_FORBIDDEN + route.extra_forbidden)),
        "done_criteria": default_done_criteria(route),
        "brakes": default_brakes(),
        "sovereignty": sovereignty.as_dict(),
    }
    frontmatter["content_sha256"] = content_sha256(frontmatter, body)
    frontmatter["approval"] = {}
    return WorkOrderDraft(frontmatter=frontmatter, body=body)


def write_work_order(draft: WorkOrderDraft, inbox_dir: str | Path) -> Path:
    inbox = Path(inbox_dir)
    inbox.mkdir(parents=True, exist_ok=True)
    filename = f"{draft.frontmatter['run_id'][:8]}-{draft.content_sha256[:8]}-{_safe_slug(draft.title, 'work-order')}.md"
    target = inbox / filename
    target.write_text(draft.to_markdown(), encoding="utf-8", newline="\n")
    return target
