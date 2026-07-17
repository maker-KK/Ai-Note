"""Quality scoring for grounded summaries."""

from __future__ import annotations

import math
from numbers import Real
from typing import Mapping, Sequence

from services.summary_grounding.config import SummaryGroundingConfig
from services.summary_grounding.models import (
    GroundedClaim,
    PUBLIC_LATENCY_STAGE_KEYS,
    SummaryQuality,
    VerificationResult,
    sanitize_public_latencies_ms,
)


SUMMARY_QUALITY_SCHEMA_VERSION = "summary-quality-v1"
SUMMARY_QUALITY_RATIO_KEYS = (
    "reference_closure",
    "evidence_coverage",
    "critical_citation_coverage",
    "model_assisted_support_precision",
    "critical_model_assisted_precision",
)
SUMMARY_QUALITY_COUNTER_KEYS = (
    "invalid_reference_count",
    "excluded_fact_count",
    "unsupported_action_count",
    "contradiction_count",
    "abstention_count",
)
SUMMARY_QUALITY_PUBLIC_KEYS = frozenset(
    {
        "enabled",
        "schema_version",
        "gate_passed",
        "gate_reasons",
        *SUMMARY_QUALITY_RATIO_KEYS,
        *SUMMARY_QUALITY_COUNTER_KEYS,
        "latencies_ms",
    }
)
WEIGHTS = {
    "one_line_summary": 2,
    "decision": 3,
    "action": 3,
    "discussion": 1,
    "next_agenda": 1,
}
GATE_REASON_ORDER = (
    "verification_fail_closed",
    "no_generated_claims",
    "evidence_coverage_below_minimum",
    "support_precision_below_minimum",
    "critical_precision_below_minimum",
    "critical_or_summary_contradiction",
)


def canonical_invalid_summary_quality() -> SummaryQuality:
    return SummaryQuality(
        enabled=True,
        schema_version=SUMMARY_QUALITY_SCHEMA_VERSION,
        gate_passed=False,
        gate_reasons=("invalid_summary_quality",),
        reference_closure=0.0,
        evidence_coverage=0.0,
        critical_citation_coverage=0.0,
        model_assisted_support_precision=0.0,
        critical_model_assisted_precision=0.0,
        invalid_reference_count=0,
        excluded_fact_count=0,
        unsupported_action_count=0,
        contradiction_count=0,
        abstention_count=0,
        latencies_ms={},
    )


def _mapping_snapshot(value: object) -> tuple[tuple[object, object], ...] | None:
    try:
        if not isinstance(value, Mapping):
            return None
        return tuple(value.items())
    except Exception:
        return None


def normalize_public_summary_quality(value: object) -> dict[str, object] | None:
    """Atomically snapshot and validate the complete public quality contract."""

    try:
        outer_items = _mapping_snapshot(value)
        if outer_items is None or len(outer_items) != len(SUMMARY_QUALITY_PUBLIC_KEYS):
            return None

        snapshot: dict[str, object] = {}
        for key, item in outer_items:
            if type(key) is not str or key in snapshot:
                return None
            snapshot[key] = item
        if set(snapshot) != SUMMARY_QUALITY_PUBLIC_KEYS:
            return None
        if snapshot["enabled"] is not True:
            return None
        if snapshot["schema_version"] != SUMMARY_QUALITY_SCHEMA_VERSION:
            return None

        gate_passed = snapshot["gate_passed"]
        raw_reasons = snapshot["gate_reasons"]
        if type(gate_passed) is not bool or type(raw_reasons) is not list:
            return None
        gate_reasons = list(raw_reasons)
        if not all(type(reason) is str for reason in gate_reasons):
            return None
        if gate_passed != (len(gate_reasons) == 0):
            return None

        ratios: dict[str, float] = {}
        for key in SUMMARY_QUALITY_RATIO_KEYS:
            metric = snapshot[key]
            if isinstance(metric, bool) or not isinstance(metric, Real):
                return None
            normalized_metric = float(metric)
            if not math.isfinite(normalized_metric) or not 0.0 <= normalized_metric <= 1.0:
                return None
            ratios[key] = normalized_metric

        counters: dict[str, int] = {}
        for key in SUMMARY_QUALITY_COUNTER_KEYS:
            counter = snapshot[key]
            if type(counter) is not int or counter < 0:
                return None
            counters[key] = counter
        if gate_passed and counters["contradiction_count"] > 0:
            return None

        latency_items = _mapping_snapshot(snapshot["latencies_ms"])
        if latency_items is None:
            return None
        latencies: dict[str, int] = {}
        for stage, latency in latency_items:
            if (
                type(stage) is not str
                or stage not in PUBLIC_LATENCY_STAGE_KEYS
                or stage in latencies
                or type(latency) is not int
                or latency < 0
            ):
                return None
            latencies[stage] = latency

        return {
            "enabled": True,
            "schema_version": SUMMARY_QUALITY_SCHEMA_VERSION,
            "gate_passed": gate_passed,
            "gate_reasons": gate_reasons,
            **ratios,
            **counters,
            "latencies_ms": latencies,
        }
    except Exception:
        return None


def normalize_summary_quality(value: object) -> SummaryQuality | None:
    """Return an exact, closed and detached SummaryQuality snapshot."""

    try:
        if type(value) is not SummaryQuality:
            return None
        if type(value.gate_reasons) is not tuple:
            return None
        candidate = {
            "enabled": value.enabled,
            "schema_version": value.schema_version,
            "gate_passed": value.gate_passed,
            "gate_reasons": list(value.gate_reasons),
            **{key: getattr(value, key) for key in SUMMARY_QUALITY_RATIO_KEYS},
            **{key: getattr(value, key) for key in SUMMARY_QUALITY_COUNTER_KEYS},
            "latencies_ms": value.latencies_ms,
        }
        normalized = normalize_public_summary_quality(candidate)
        if normalized is None:
            return None
        return SummaryQuality(
            enabled=True,
            schema_version=SUMMARY_QUALITY_SCHEMA_VERSION,
            gate_passed=normalized["gate_passed"],
            gate_reasons=tuple(normalized["gate_reasons"]),
            reference_closure=normalized["reference_closure"],
            evidence_coverage=normalized["evidence_coverage"],
            critical_citation_coverage=normalized["critical_citation_coverage"],
            model_assisted_support_precision=normalized[
                "model_assisted_support_precision"
            ],
            critical_model_assisted_precision=normalized[
                "critical_model_assisted_precision"
            ],
            invalid_reference_count=normalized["invalid_reference_count"],
            excluded_fact_count=normalized["excluded_fact_count"],
            unsupported_action_count=normalized["unsupported_action_count"],
            contradiction_count=normalized["contradiction_count"],
            abstention_count=normalized["abstention_count"],
            latencies_ms=normalized["latencies_ms"],
        )
    except Exception:
        return None


def is_valid_summary_quality_dict(value: object) -> bool:
    return normalize_public_summary_quality(value) is not None


def _claim_weight(claim: GroundedClaim) -> int:
    return WEIGHTS.get(claim.kind, 0)


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _ordered_reasons(reasons: Sequence[str]) -> tuple[str, ...]:
    reason_set = set(reasons)
    return tuple(reason for reason in GATE_REASON_ORDER if reason in reason_set)


def _verification_closure_fail_closed(verification: VerificationResult) -> bool:
    closure_prefixes = (
        "verifier:missing_claim_ids:",
        "verifier:extra_claim_ids:",
        "verifier:duplicate_claim_ids:",
    )
    return verification.fail_closed and any(
        reason.startswith(closure_prefixes)
        for reason in verification.reasons
    )


def _supported_critical_abstention(
    claims: Sequence[GroundedClaim],
    by_claim: Mapping[str, str],
) -> bool:
    return any(
        claim.kind == "abstention"
        and claim.evidence_ids
        and by_claim.get(claim.claim_id) == "supported"
        for claim in claims
    )


def score_summary(
    claims: Sequence[GroundedClaim],
    verification: VerificationResult,
    config: SummaryGroundingConfig,
    *,
    counters: Mapping[str, int],
    latencies_ms: Mapping[str, object],
) -> SummaryQuality:
    by_claim = verification.by_claim
    total_weight = sum(_claim_weight(claim) for claim in claims)
    supported_weight = sum(
        _claim_weight(claim)
        for claim in claims
        if claim.evidence_ids and by_claim.get(claim.claim_id) == "supported"
    )
    evidence_weight = sum(
        _claim_weight(claim) for claim in claims if claim.evidence_ids
    )
    critical = tuple(
        claim for claim in claims if claim.kind in {"decision", "action"}
    )
    critical_weight = sum(_claim_weight(claim) for claim in critical)
    critical_supported = sum(
        _claim_weight(claim)
        for claim in critical
        if claim.evidence_ids and by_claim.get(claim.claim_id) == "supported"
    )
    critical_evidence_weight = sum(
        _claim_weight(claim) for claim in critical if claim.evidence_ids
    )

    evidence_coverage = evidence_weight / total_weight if total_weight else 0.0
    support_precision = supported_weight / total_weight if total_weight else 0.0
    has_critical_abstention = _supported_critical_abstention(claims, by_claim)
    critical_precision = (
        critical_supported / critical_weight
        if critical_weight
        else (1.0 if has_critical_abstention else 0.0)
    )
    critical_citation_coverage = (
        critical_evidence_weight / critical_weight
        if critical_weight
        else (1.0 if has_critical_abstention else 0.0)
    )
    expected_ids = {claim.claim_id for claim in claims}
    reference_closure = (
        0.0
        if not claims or verification.fail_closed
        else sum(1 for claim in claims if claim.claim_id in by_claim) / len(claims)
    )
    contradictions = sum(
        1 for verdict in verification.verdicts if verdict.verdict == "contradicted"
    )
    abstentions = sum(
        1
        for verdict in verification.verdicts
        if verdict.claim_id in expected_ids and verdict.verdict == "abstain"
    )
    derived_unsupported_actions = sum(
        1
        for claim in critical
        if claim.kind == "action"
        and by_claim.get(claim.claim_id) in {"unsupported", "contradicted", "abstain"}
    )

    reasons: list[str] = []
    if verification.fail_closed:
        reasons.append("verification_fail_closed")
    if not _verification_closure_fail_closed(verification):
        if total_weight == 0:
            reasons.append("no_generated_claims")
        if evidence_coverage < config.min_evidence_coverage:
            reasons.append("evidence_coverage_below_minimum")
        if support_precision < config.min_evidence_coverage:
            reasons.append("support_precision_below_minimum")
        if critical_precision < config.min_critical_precision:
            reasons.append("critical_precision_below_minimum")
        if config.require_zero_contradictions and contradictions:
            reasons.append("critical_or_summary_contradiction")

    gate_reasons = _ordered_reasons(reasons)
    return SummaryQuality(
        enabled=True,
        schema_version=SUMMARY_QUALITY_SCHEMA_VERSION,
        gate_passed=not gate_reasons,
        gate_reasons=gate_reasons,
        reference_closure=reference_closure,
        evidence_coverage=evidence_coverage,
        critical_citation_coverage=critical_citation_coverage,
        model_assisted_support_precision=support_precision,
        critical_model_assisted_precision=critical_precision,
        invalid_reference_count=_safe_int(counters.get("invalid_reference_count")),
        excluded_fact_count=_safe_int(counters.get("excluded_fact_count")),
        unsupported_action_count=_safe_int(
            counters.get("unsupported_action_count"),
            derived_unsupported_actions,
        ),
        contradiction_count=contradictions,
        abstention_count=abstentions,
        latencies_ms=sanitize_public_latencies_ms(latencies_ms),
    )
