"""Small JSONL ledger for data-class binding."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from services.loop_sovereignty import normalize_data_class


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def record_sovereignty(path: str | Path, run_id: str, data_class: str) -> None:
    append_jsonl(
        path,
        {
            "event": "sovereignty_classified",
            "run_id": run_id,
            "data_class": normalize_data_class(data_class),
            "recorded_at": datetime.now(UTC).isoformat(),
        },
    )


def load_sovereignty_class(path: str | Path, run_id: str) -> str | None:
    target = Path(path)
    if not target.exists():
        return None
    found: str | None = None
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("event") == "sovereignty_classified" and record.get("run_id") == run_id:
                found = normalize_data_class(record.get("data_class"))
    return found
