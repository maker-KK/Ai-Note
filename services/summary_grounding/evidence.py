"""Build deterministic evidence ledgers from Whisper segments."""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from typing import Any, Mapping, Sequence

from services.summary_grounding.models import (
    LEDGER_SCHEMA_VERSION,
    EvidenceChunk,
    EvidenceLedger,
    EvidenceUnit,
)


def normalize_evidence_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("evidence text must be a string")
    normalized = unicodedata.normalize("NFC", value)
    return " ".join(normalized.split())


def _validate_timestamp(value: Any, name: str, segment_index: int) -> float:
    if isinstance(value, bool):
        raise ValueError(f"segment {segment_index} {name} must be a finite number")
    try:
        timestamp = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"segment {segment_index} {name} must be a finite number") from exc
    if not math.isfinite(timestamp):
        raise ValueError(f"segment {segment_index} {name} must be finite")
    return timestamp


def _transcript_hash(texts: Sequence[str]) -> str:
    payload = json.dumps(
        list(texts),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_evidence_ledger(segments: Sequence[Mapping[str, Any]]) -> EvidenceLedger:
    prepared: list[tuple[int, float, float, str]] = []
    canonical_texts: list[str] = []

    for segment_index, segment in enumerate(segments):
        text = normalize_evidence_text(segment.get("text", ""))
        if not text:
            continue

        raw_start = _validate_timestamp(segment.get("start"), "start", segment_index)
        raw_end = _validate_timestamp(segment.get("end"), "end", segment_index)
        if raw_start < 0:
            raise ValueError(f"segment {segment_index} start must be non-negative")
        if raw_end <= raw_start:
            raise ValueError(f"segment {segment_index} end must be greater than start")

        start = round(raw_start, 3)
        end = round(raw_end, 3)
        if end <= start:
            raise ValueError(
                f"segment {segment_index} end must be greater than start after rounding"
            )

        prepared.append((segment_index, start, end, text))
        canonical_texts.append(text)

    transcript_sha256 = _transcript_hash(canonical_texts)
    units = tuple(
        EvidenceUnit(
            evidence_id=f"E{evidence_index:06d}",
            segment_index=segment_index,
            start=start,
            end=end,
            text=text,
            transcript_sha256=transcript_sha256,
        )
        for evidence_index, (segment_index, start, end, text) in enumerate(
            prepared,
            start=1,
        )
    )
    return EvidenceLedger(
        schema_version=LEDGER_SCHEMA_VERSION,
        transcript_sha256=transcript_sha256,
        units=units,
    )


def build_evidence_chunks(
    ledger: EvidenceLedger,
    max_chunks: int = 4,
    target_chars: int = 12000,
    overlap_units: int = 2,
) -> tuple[EvidenceChunk, ...]:
    if not 1 <= max_chunks <= 4:
        raise ValueError("max_chunks must be between 1 and 4")
    if target_chars < 1:
        raise ValueError("target_chars must be at least 1")
    if overlap_units < 0:
        raise ValueError("overlap_units must be non-negative")
    if not ledger.units:
        return ()

    cores: list[tuple[EvidenceUnit, ...]] = []
    current: list[EvidenceUnit] = []
    current_chars = 0
    unit_index = 0

    while unit_index < len(ledger.units):
        if len(cores) == max_chunks - 1:
            cores.append(tuple([*current, *ledger.units[unit_index:]]))
            current = []
            break

        unit = ledger.units[unit_index]
        unit_chars = len(unit.text)
        if current and current_chars + unit_chars > target_chars:
            cores.append(tuple(current))
            current = []
            current_chars = 0
            continue

        current.append(unit)
        current_chars += unit_chars
        unit_index += 1

    if current:
        cores.append(tuple(current))

    chunks: list[EvidenceChunk] = []
    previous_core: tuple[EvidenceUnit, ...] = ()
    for chunk_index, core in enumerate(cores, start=1):
        overlap = previous_core[-overlap_units:] if overlap_units else ()
        chunks.append(
            EvidenceChunk(
                chunk_id=f"C{chunk_index:06d}",
                transcript_sha256=ledger.transcript_sha256,
                units=tuple([*overlap, *core]),
            )
        )
        previous_core = core

    return tuple(chunks)


def evidence_excerpt(ledger: EvidenceLedger, evidence_ids: Sequence[str]) -> str:
    requested = set(evidence_ids)
    known = {unit.evidence_id for unit in ledger.units}
    unknown = requested - known
    if unknown:
        raise ValueError(f"unknown evidence ids: {', '.join(sorted(unknown))}")
    return "\n".join(unit.text for unit in ledger.units if unit.evidence_id in requested)
