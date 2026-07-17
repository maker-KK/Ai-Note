"""Privacy-bounded evidence artifact writer."""

from __future__ import annotations

import json
import re
import uuid
from hashlib import sha256
from pathlib import Path
from typing import Any

from services.summary_grounding.models import GroundedSummaryOutcome


SUMMARY_ARTIFACT_SCHEMA_VERSION = "summary-evidence-artifact-v1"
SUMMARY_QUALITY_SCHEMA_VERSION = "summary-quality-v1"
EXCERPT_MIN_QUOTE_CHARS = 120
EXCERPT_FRAGMENT_CHARS = 24
_JOB_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_PRIVATE_TERMS = (
    "api_key",
    "raw",
    "prompt",
    "response",
    "transcript",
    "quote",
    "credential",
    "auth",
    "label",
    "path",
    "token",
    "secret",
    "password",
    "bearer",
)
_VERSION_RULES = {
    "model": (64, re.compile(r"^[A-Za-z0-9._:-]+$")),
    "schema_version": (64, re.compile(r"^[A-Za-z0-9._:-]+$")),
    "engine": (64, re.compile(r"^[A-Za-z0-9._:-]+$")),
    "commit": (40, re.compile(r"^[a-fA-F0-9]{7,40}$")),
}


def _sanitize_job_id(job_id: str) -> str:
    sanitized = _JOB_ID_RE.sub("_", job_id).strip("_-")
    return sanitized or "job"


def _private_marker(value: object) -> bool:
    normalized = str(value).lower()
    return any(term in normalized for term in _PRIVATE_TERMS)


def _path_like(value: object) -> bool:
    text = str(value)
    return "/" in text or "\\" in text or bool(re.match(r"^[A-Za-z]:", text))


def _safe_version_value(key: str, value: object) -> str | None:
    rule = _VERSION_RULES.get(key)
    if rule is None or _private_marker(key) or _private_marker(value) or _path_like(value):
        return None
    text = str(value)
    max_length, pattern = rule
    if len(text) > max_length or not pattern.match(text):
        return None
    return text


def _version_record(outcome: GroundedSummaryOutcome) -> dict[str, str]:
    versions = {
        "artifact_schema": SUMMARY_ARTIFACT_SCHEMA_VERSION,
        "summary_quality_schema": SUMMARY_QUALITY_SCHEMA_VERSION,
    }
    for key, value in outcome.versions.items():
        safe_value = _safe_version_value(str(key), value)
        if safe_value is None:
            continue
        versions[str(key)] = safe_value
    return versions


def _quote_excerpt(quote: str) -> dict[str, Any] | None:
    if len(quote) < EXCERPT_MIN_QUOTE_CHARS:
        return None
    fragment = quote[:EXCERPT_FRAGMENT_CHARS]
    return {
        "fragment": fragment,
        "omitted_count": len(quote) - len(fragment),
    }


def _fact_record(fact: Any) -> dict[str, Any]:
    quote = str(fact.supporting_quote or "")
    return {
        "fact_id": fact.fact_id,
        "source_fact_ids": list(fact.source_fact_ids),
        "category": fact.category,
        "statement": fact.statement,
        "evidence_ids": list(fact.evidence_ids),
        "quote_sha256": sha256(quote.encode("utf-8")).hexdigest() if quote else None,
        "quote_length": len(quote),
        "selected_excerpt": _quote_excerpt(quote),
    }


def _claim_record(claim: Any) -> dict[str, Any]:
    return {
        "claim_id": claim.claim_id,
        "section": claim.section,
        "evidence_ids": list(claim.evidence_ids),
    }


def _verdict_record(verdict: Any) -> dict[str, Any]:
    return {
        "claim_id": verdict.claim_id,
        "verdict": verdict.verdict,
        "evidence_ids": list(verdict.evidence_ids),
    }


def _counter_record(outcome: GroundedSummaryOutcome) -> dict[str, int]:
    quality = outcome.quality
    return {
        "invalid_reference_count": quality.invalid_reference_count,
        "excluded_fact_count": quality.excluded_fact_count,
        "unsupported_action_count": quality.unsupported_action_count,
        "contradiction_count": quality.contradiction_count,
        "abstention_count": quality.abstention_count,
    }


def _quality_record(outcome: GroundedSummaryOutcome) -> dict[str, Any]:
    quality = outcome.quality.as_dict()
    quality["schema_version"] = SUMMARY_QUALITY_SCHEMA_VERSION
    return quality


def _artifact_payload(outcome: GroundedSummaryOutcome) -> dict[str, Any]:
    quality = _quality_record(outcome)
    return {
        "schema_version": SUMMARY_ARTIFACT_SCHEMA_VERSION,
        "versions": _version_record(outcome),
        "transcript_sha256": outcome.transcript_sha256,
        "quality": quality,
        "validated_facts": [
            _fact_record(fact) for fact in outcome.validated_facts
        ],
        "claims": [_claim_record(claim) for claim in outcome.claims],
        "verifier_verdicts": [
            _verdict_record(verdict) for verdict in outcome.verification.verdicts
        ],
        "counters": _counter_record(outcome),
        "latencies_ms": dict(quality["latencies_ms"]),
    }


def write_evidence_artifact(
    directory: Path,
    job_id: str,
    outcome: GroundedSummaryOutcome,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{_sanitize_job_id(job_id)}.summary-evidence.json"
    temp_path = directory / f".{target.name}.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(
        _artifact_payload(outcome),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    try:
        temp_path.write_text(payload + "\n", encoding="utf-8")
        temp_path.replace(target)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return target
