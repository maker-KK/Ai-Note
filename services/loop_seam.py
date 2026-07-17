"""Feature-flagged action_items -> Work Order draft seam."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from services.loop_classifier import classify_machine_executable
from services.loop_ledger import load_sovereignty_class, record_sovereignty
from services.loop_sovereignty import classify_sensitivity, normalize_data_class
from services.loop_wo_adapter import WorkOrderDraft, adapt_action_item_to_wo, write_work_order


@dataclass(frozen=True)
class LoopEmitResult:
    run_id: str
    enabled: bool
    data_class: str
    drafts: tuple[WorkOrderDraft, ...] = ()
    written_paths: tuple[Path, ...] = ()
    excluded: tuple[dict[str, Any], ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "run_id": self.run_id,
            "data_class": self.data_class,
            "draft_count": len(self.drafts),
            "excluded_count": len(self.excluded),
            "inbox_paths": [str(path) for path in self.written_paths],
            "excluded": list(self.excluded),
            "notes": list(self.notes),
        }


def emit_action_items(
    action_items: Iterable[Mapping[str, Any]],
    *,
    meeting_ctx: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    enabled: bool = False,
    inbox_dir: str | Path = ".loop/inbox",
    ledger_path: str | Path | None = None,
    run_id: str,
) -> LoopEmitResult:
    ctx = dict(meeting_ctx or {})
    ctx["run_id"] = run_id

    ledger_data_class = load_sovereignty_class(ledger_path, run_id) if ledger_path else None
    data_class = normalize_data_class(ledger_data_class or ctx.get("data_class") or classify_sensitivity(ctx))
    ctx["data_class"] = data_class

    if not enabled:
        return LoopEmitResult(
            run_id=run_id,
            enabled=False,
            data_class=data_class,
            notes=("LOOP_SEAM_ENABLED=false; no Work Orders written.",),
        )

    if ledger_path:
        record_sovereignty(ledger_path, run_id, data_class)

    drafts: list[WorkOrderDraft] = []
    written: list[Path] = []
    excluded: list[dict[str, Any]] = []

    for index, raw_item in enumerate(action_items):
        item = dict(raw_item)
        item.setdefault("index", index)
        decision = classify_machine_executable(item, meta)
        if not decision.is_executable:
            excluded.append(
                {
                    "index": index,
                    "task": str(item.get("task") or item.get("title") or ""),
                    "reason": decision.reason,
                }
            )
            continue

        draft = adapt_action_item_to_wo(item, ctx, run_id, meta, decision=decision, data_class=data_class)
        if draft is None:
            excluded.append(
                {
                    "index": index,
                    "task": str(item.get("task") or item.get("title") or ""),
                    "reason": "adapter-returned-none",
                }
            )
            continue
        drafts.append(draft)
        written.append(write_work_order(draft, inbox_dir))

    return LoopEmitResult(
        run_id=run_id,
        enabled=True,
        data_class=data_class,
        drafts=tuple(drafts),
        written_paths=tuple(written),
        excluded=tuple(excluded),
    )
