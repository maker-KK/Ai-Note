"""Immutable evidence ledger and grounded summary models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


LEDGER_SCHEMA_VERSION = "summary-evidence-v1"
PUBLIC_LATENCY_STAGE_KEYS = (
    "ledger",
    "chunking",
    "extraction",
    "fact_validation",
    "synthesis",
    "claim_validation",
    "verification",
    "rendering",
    "artifact",
    "total",
)


def sanitize_public_latencies_ms(values: Mapping[str, object]) -> dict[str, int]:
    latencies: dict[str, int] = {}
    for key, value in values.items():
        stage = str(key)
        if stage not in PUBLIC_LATENCY_STAGE_KEYS:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        latencies[stage] = value
    return latencies


@dataclass(frozen=True)
class EvidenceUnit:
    evidence_id: str
    segment_index: int
    start: float
    end: float
    text: str
    transcript_sha256: str


@dataclass(frozen=True)
class EvidenceLedger:
    schema_version: str
    transcript_sha256: str
    units: tuple[EvidenceUnit, ...]


@dataclass(frozen=True)
class EvidenceChunk:
    chunk_id: str
    transcript_sha256: str
    units: tuple[EvidenceUnit, ...]


@dataclass(frozen=True)
class SummaryContext:
    meeting_date: str
    participants: tuple[str, ...] = ()
    project_hint: str | None = None
    prior_context: str = ""
    meeting_notes: str = ""


@dataclass(frozen=True)
class ValidatedFact:
    fact_id: str
    source_fact_ids: tuple[str, ...]
    category: str
    statement: str
    evidence_ids: tuple[str, ...]
    supporting_quote: str
    owner_name: str | None = None
    due_date: str | None = None
    priority: str | None = None
    confidence: float = 0.0
    chunk_index: int = 0
    fact_index: int = 0
    owner_provenance: dict[str, Any] | None = None
    due_date_provenance: dict[str, Any] | None = None


@dataclass(frozen=True)
class FactValidationResult:
    valid_facts: tuple[ValidatedFact, ...] = ()
    invalid_payload_count: int = 0
    invalid_schema_count: int = 0
    invalid_hash_count: int = 0
    invalid_reference_count: int = 0
    invalid_quote_count: int = 0
    invalid_field_count: int = 0
    invalid_provenance_count: int = 0
    duplicate_fact_count: int = 0
    reasons: tuple[str, ...] = ()

    @property
    def valid_fact_ids(self) -> tuple[str, ...]:
        return tuple(fact.fact_id for fact in self.valid_facts)


@dataclass(frozen=True)
class GroundedClaim:
    claim_id: str
    section: str
    text: str
    evidence_ids: tuple[str, ...]
    owner_name: str | None = None
    due_date: str | None = None
    priority: str | None = None

    @property
    def kind(self) -> str:
        return {
            "one_line_summary": "one_line_summary",
            "topics": "discussion",
            "decisions": "decision",
            "actions": "action",
            "next_agenda": "next_agenda",
            "abstentions": "abstention",
        }.get(self.section, self.section)


@dataclass(frozen=True)
class ClaimValidationResult:
    claims: tuple[GroundedClaim, ...] = ()
    invalid_payload_count: int = 0
    invalid_reference_count: int = 0
    invalid_field_count: int = 0
    duplicate_claim_id_count: int = 0
    duplicate_action_count: int = 0
    section_mismatch_count: int = 0
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimVerdict:
    claim_id: str
    verdict: str
    evidence_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class VerificationResult:
    verdicts: tuple[ClaimVerdict, ...] = ()
    fail_closed: bool = False
    critical_failure_count: int = 0
    reasons: tuple[str, ...] = ()

    @property
    def supported_claim_ids(self) -> tuple[str, ...]:
        return tuple(
            verdict.claim_id
            for verdict in self.verdicts
            if verdict.verdict == "supported"
        )

    @property
    def unsupported_claim_ids(self) -> tuple[str, ...]:
        return tuple(
            verdict.claim_id
            for verdict in self.verdicts
            if verdict.verdict == "unsupported"
        )

    @property
    def contradicted_claim_ids(self) -> tuple[str, ...]:
        return tuple(
            verdict.claim_id
            for verdict in self.verdicts
            if verdict.verdict == "contradicted"
        )

    @property
    def abstained_claim_ids(self) -> tuple[str, ...]:
        return tuple(
            verdict.claim_id
            for verdict in self.verdicts
            if verdict.verdict == "abstain"
        )

    @property
    def by_claim(self) -> dict[str, str]:
        return {verdict.claim_id: verdict.verdict for verdict in self.verdicts}


@dataclass(frozen=True)
class ValidatedSynthesis:
    context: SummaryContext
    transcript_sha256: str
    one_line_summary: GroundedClaim | None = None
    topics: tuple[GroundedClaim, ...] = ()
    decisions: tuple[GroundedClaim, ...] = ()
    actions: tuple[GroundedClaim, ...] = ()
    next_agenda: tuple[GroundedClaim, ...] = ()
    abstentions: tuple[GroundedClaim, ...] = ()
    schema_version: str = "grounded-synthesis-v1"
    model_markdown: str = ""


@dataclass(frozen=True)
class SummaryQuality:
    enabled: bool
    schema_version: str
    gate_passed: bool
    gate_reasons: tuple[str, ...]
    reference_closure: float
    evidence_coverage: float
    critical_citation_coverage: float
    model_assisted_support_precision: float
    critical_model_assisted_precision: float
    invalid_reference_count: int
    excluded_fact_count: int
    unsupported_action_count: int
    contradiction_count: int
    abstention_count: int
    latencies_ms: Mapping[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "schema_version": self.schema_version,
            "gate_passed": self.gate_passed,
            "gate_reasons": list(self.gate_reasons),
            "reference_closure": self.reference_closure,
            "evidence_coverage": self.evidence_coverage,
            "critical_citation_coverage": self.critical_citation_coverage,
            "model_assisted_support_precision": self.model_assisted_support_precision,
            "critical_model_assisted_precision": (
                self.critical_model_assisted_precision
            ),
            "invalid_reference_count": self.invalid_reference_count,
            "excluded_fact_count": self.excluded_fact_count,
            "unsupported_action_count": self.unsupported_action_count,
            "contradiction_count": self.contradiction_count,
            "abstention_count": self.abstention_count,
            "latencies_ms": sanitize_public_latencies_ms(self.latencies_ms),
        }


@dataclass(frozen=True)
class GroundedSummaryOutcome:
    transcript_sha256: str
    summary: Mapping[str, Any]
    quality: SummaryQuality
    validated_facts: tuple[ValidatedFact, ...] = ()
    claims: tuple[GroundedClaim, ...] = ()
    verification: VerificationResult = field(default_factory=VerificationResult)
    warnings: tuple[str, ...] = ()
    versions: Mapping[str, str] = field(default_factory=dict)
    private_debug: Mapping[str, Any] = field(default_factory=dict)

    @property
    def validated_fact_ids(self) -> tuple[str, ...]:
        return tuple(fact.fact_id for fact in self.validated_facts)
