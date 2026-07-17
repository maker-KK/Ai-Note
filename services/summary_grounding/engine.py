"""Bounded parallel orchestration for grounded summary generation."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from typing import Any, Mapping, Protocol, Sequence

from prompts.grounded_summary import (
    CLAIM_VERIFICATION_SYSTEM_PROMPT,
    FACT_EXTRACTION_SYSTEM_PROMPT,
    GROUNDED_SYNTHESIS_SYSTEM_PROMPT,
    render_claim_verification_prompt,
    render_fact_extraction_prompt,
    render_grounded_synthesis_prompt,
)
from services.summary_grounding.artifacts import write_evidence_artifact
from services.summary_grounding.config import SummaryGroundingConfig
from services.summary_grounding.evidence import build_evidence_chunks, build_evidence_ledger
from services.summary_grounding.models import (
    EvidenceChunk,
    EvidenceLedger,
    GroundedClaim,
    GroundedSummaryOutcome,
    SummaryContext,
    SummaryQuality,
    ValidatedFact,
    VerificationResult,
)
from services.summary_grounding.quality import (
    SUMMARY_QUALITY_SCHEMA_VERSION,
    score_summary,
)
from services.summary_grounding.renderer import render_grounded_summary
from services.summary_grounding.schemas import (
    CLAIM_VERIFICATION_SCHEMA,
    FACT_EXTRACTION_SCHEMA,
    GROUNDED_SYNTHESIS_SCHEMA,
)
from services.summary_grounding.validation import (
    apply_verdicts,
    validate_extracted_facts,
    validate_synthesis,
)


ENGINE_VERSION = "grounded-summary-engine-v1"
_MAX_ENGINE_WORKERS = 4


class StructuredCall(Protocol):
    """Keyword-only callable matching services.llm.generate_structured."""

    def __call__(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any],
    ) -> dict[str, Any]:
        ...


class _StageTimings:
    def __init__(self) -> None:
        self._started = time.perf_counter()
        self._latencies: dict[str, int] = {}

    def record(self, stage: str, started: float) -> None:
        self._latencies[stage] = max(
            0,
            int(round((time.perf_counter() - started) * 1000)),
        )

    def snapshot(self) -> dict[str, int]:
        values = dict(self._latencies)
        values["total"] = max(
            0,
            int(round((time.perf_counter() - self._started) * 1000)),
        )
        return values


def _bounded_worker_count(config: SummaryGroundingConfig) -> int:
    try:
        configured = int(config.max_workers)
    except (TypeError, ValueError):
        configured = 1
    return max(1, min(_MAX_ENGINE_WORKERS, configured))


def _participants_csv(context: SummaryContext) -> str:
    return ", ".join(context.participants)


def _chunk_index(chunk: EvidenceChunk) -> int:
    return int(chunk.chunk_id.removeprefix("C"))


def _chunk_evidence_ids(chunk: EvidenceChunk) -> frozenset[str]:
    return frozenset(unit.evidence_id for unit in chunk.units)


def _chunk_text(chunk: EvidenceChunk) -> str:
    return "\n".join(
        f"{unit.evidence_id} [{unit.start:.3f}-{unit.end:.3f}] {unit.text}"
        for unit in chunk.units
    )


def _trusted_context(context: SummaryContext, ledger: EvidenceLedger) -> dict[str, Any]:
    return {
        "meeting_date": context.meeting_date,
        "participants": list(context.participants),
        "project_hint": context.project_hint,
        "transcript_sha256": ledger.transcript_sha256,
    }


def _fact_records(facts: Sequence[ValidatedFact]) -> list[dict[str, Any]]:
    return [
        {
            "fact_id": fact.fact_id,
            "source_fact_ids": list(fact.source_fact_ids),
            "category": fact.category,
            "statement": fact.statement,
            "evidence_ids": list(fact.evidence_ids),
            "owner_name": fact.owner_name,
            "due_date": fact.due_date,
            "priority": fact.priority,
            "confidence": fact.confidence,
        }
        for fact in facts
    ]


def _claim_records(claims: Sequence[GroundedClaim]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for claim in claims:
        record: dict[str, Any] = {
            "claim_id": claim.claim_id,
            "section": claim.section,
            "text": claim.text,
            "evidence_ids": list(claim.evidence_ids),
        }
        if claim.owner_name is not None:
            record["owner_name"] = claim.owner_name
        if claim.due_date is not None:
            record["due_date"] = claim.due_date
        if claim.priority is not None:
            record["priority"] = claim.priority
        records.append(record)
    return records


def _selected_evidence_excerpts(
    ledger: EvidenceLedger,
    claims: Sequence[GroundedClaim],
) -> list[dict[str, str]]:
    by_id = {unit.evidence_id: unit for unit in ledger.units}
    order = {unit.evidence_id: index for index, unit in enumerate(ledger.units)}
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for claim in claims:
        for evidence_id in sorted(claim.evidence_ids, key=lambda item: order.get(item, 10**9)):
            key = (claim.claim_id, evidence_id)
            if key in seen or evidence_id not in by_id:
                continue
            seen.add(key)
            selected.append((claim.claim_id, evidence_id))
    return [
        {
            "claim_id": claim_id,
            "evidence_id": evidence_id,
            "text": by_id[evidence_id].text,
        }
        for claim_id, evidence_id in selected
    ]


def _excluded_fact_count(result: Any) -> int:
    return (
        result.invalid_payload_count
        + result.invalid_reference_count
        + result.invalid_quote_count
        + result.invalid_field_count
        + result.invalid_provenance_count
        + result.duplicate_fact_count
    )


def _verify_extraction_payload_closure(
    payload: Any,
    *,
    expected_chunk: EvidenceChunk,
    ledger: EvidenceLedger,
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("invalid extraction payload")

    expected_chunk_index = _chunk_index(expected_chunk)
    if payload.get("chunk_index") != expected_chunk_index:
        raise ValueError("extraction payload chunk mismatch")
    if payload.get("transcript_sha256") != ledger.transcript_sha256:
        raise ValueError("extraction payload transcript mismatch")

    facts = payload.get("facts")
    if not isinstance(facts, Sequence) or isinstance(facts, (str, bytes)):
        raise ValueError("extraction payload facts invalid")

    chunk_evidence_ids = _chunk_evidence_ids(expected_chunk)
    for raw_fact in facts:
        if not isinstance(raw_fact, Mapping):
            raise ValueError("extraction fact invalid")
        if raw_fact.get("chunk_index") != expected_chunk_index:
            raise ValueError("extraction fact chunk mismatch")
        raw_evidence_ids = raw_fact.get("evidence_ids")
        if not isinstance(raw_evidence_ids, Sequence) or isinstance(
            raw_evidence_ids,
            (str, bytes),
        ):
            raise ValueError("extraction fact evidence invalid")
        if any(evidence_id not in chunk_evidence_ids for evidence_id in raw_evidence_ids):
            raise ValueError("extraction fact evidence outside chunk")

    return payload


def _verification_failure_reason(verification: VerificationResult) -> str:
    closure_prefixes = (
        "verifier:missing_claim_ids:",
        "verifier:extra_claim_ids:",
        "verifier:duplicate_claim_ids:",
    )
    if any(
        reason.startswith(closure_prefixes)
        for reason in verification.reasons
    ):
        return "verification_fail_closed"
    return "verifier_failed"


def _failure_quality(
    *,
    reason: str,
    config: SummaryGroundingConfig,
    timings: _StageTimings,
    verification: VerificationResult | None = None,
    invalid_reference_count: int = 0,
    excluded_fact_count: int = 0,
) -> SummaryQuality:
    verification = verification or VerificationResult()
    return SummaryQuality(
        enabled=config.enabled,
        schema_version=SUMMARY_QUALITY_SCHEMA_VERSION,
        gate_passed=False,
        gate_reasons=(reason,),
        reference_closure=0.0,
        evidence_coverage=0.0,
        critical_citation_coverage=0.0,
        model_assisted_support_precision=0.0,
        critical_model_assisted_precision=0.0,
        invalid_reference_count=invalid_reference_count,
        excluded_fact_count=excluded_fact_count,
        unsupported_action_count=verification.critical_failure_count,
        contradiction_count=len(verification.contradicted_claim_ids),
        abstention_count=len(verification.abstained_claim_ids),
        latencies_ms=timings.snapshot(),
    )


class GroundedSummaryEngine:
    def __init__(
        self,
        config: SummaryGroundingConfig,
        structured_call: StructuredCall,
    ) -> None:
        self._config = config
        self._structured_call = structured_call

    def summarize(
        self,
        *,
        segments: Sequence[Mapping[str, Any]],
        context: SummaryContext,
        job_id: str,
    ) -> GroundedSummaryOutcome:
        timings = _StageTimings()
        try:
            started = time.perf_counter()
            ledger = build_evidence_ledger(segments)
            timings.record("ledger", started)
        except Exception:
            return self._review_outcome(
                context=context,
                ledger=None,
                reason="evidence_ledger_failed",
                timings=timings,
                job_id=job_id,
            )

        if not ledger.units:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="empty_evidence_ledger",
                timings=timings,
                job_id=job_id,
            )

        started = time.perf_counter()
        chunks = build_evidence_chunks(ledger, max_chunks=_bounded_worker_count(self._config))
        timings.record("chunking", started)
        if not chunks:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="empty_evidence_ledger",
                timings=timings,
                job_id=job_id,
            )

        try:
            extraction_payloads, extraction_errors = self._extract_all(
                chunks,
                context,
                ledger,
                timings,
            )
        except Exception:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="extraction_failed",
                timings=timings,
                job_id=job_id,
            )
        if not extraction_payloads:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="extraction_failed",
                timings=timings,
                job_id=job_id,
            )

        try:
            started = time.perf_counter()
            fact_result = validate_extracted_facts(extraction_payloads, ledger, context)
            timings.record("fact_validation", started)
        except Exception:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="no_validated_facts",
                timings=timings,
                job_id=job_id,
            )
        extraction_errors += fact_result.invalid_payload_count
        if not fact_result.valid_facts:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="no_validated_facts",
                timings=timings,
                job_id=job_id,
                invalid_reference_count=fact_result.invalid_reference_count,
                excluded_fact_count=_excluded_fact_count(fact_result),
            )

        try:
            started = time.perf_counter()
            synthesis_payload = self._synthesize(fact_result.valid_facts, context, ledger)
            timings.record("synthesis", started)
        except Exception:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="synthesis_failed",
                timings=timings,
                job_id=job_id,
                invalid_reference_count=fact_result.invalid_reference_count,
                excluded_fact_count=_excluded_fact_count(fact_result),
            )

        try:
            started = time.perf_counter()
            claim_result = validate_synthesis(
                synthesis_payload,
                fact_result.valid_facts,
                ledger,
            )
            timings.record("claim_validation", started)
        except Exception:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="invalid_synthesis",
                timings=timings,
                job_id=job_id,
                invalid_reference_count=fact_result.invalid_reference_count,
                excluded_fact_count=_excluded_fact_count(fact_result),
            )
        if claim_result.invalid_payload_count or not claim_result.claims:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="invalid_synthesis",
                timings=timings,
                job_id=job_id,
                invalid_reference_count=(
                    fact_result.invalid_reference_count
                    + claim_result.invalid_reference_count
                ),
                excluded_fact_count=_excluded_fact_count(fact_result),
            )

        try:
            started = time.perf_counter()
            verifier_payload = self._verify(claim_result.claims, ledger)
            verification = apply_verdicts(claim_result.claims, verifier_payload)
            timings.record("verification", started)
        except Exception:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason="verifier_failed",
                timings=timings,
                job_id=job_id,
                claims=claim_result.claims,
                invalid_reference_count=(
                    fact_result.invalid_reference_count
                    + claim_result.invalid_reference_count
                ),
                excluded_fact_count=_excluded_fact_count(fact_result),
            )
        if verification.fail_closed:
            return self._review_outcome(
                context=context,
                ledger=ledger,
                reason=_verification_failure_reason(verification),
                timings=timings,
                job_id=job_id,
                claims=claim_result.claims,
                verification=verification,
                invalid_reference_count=(
                    fact_result.invalid_reference_count
                    + claim_result.invalid_reference_count
                ),
                excluded_fact_count=_excluded_fact_count(fact_result),
            )

        counters = {
            "invalid_reference_count": (
                fact_result.invalid_reference_count
                + claim_result.invalid_reference_count
            ),
            "excluded_fact_count": _excluded_fact_count(fact_result),
            "unsupported_action_count": verification.critical_failure_count,
        }
        quality = score_summary(
            claim_result.claims,
            verification,
            self._config,
            counters=counters,
            latencies_ms=timings.snapshot(),
        )
        if extraction_errors:
            quality = replace(
                quality,
                gate_passed=False,
                gate_reasons=("partial_extraction_failed",),
                latencies_ms=timings.snapshot(),
            )

        started = time.perf_counter()
        summary = render_grounded_summary(
            context=context,
            transcript_sha256=ledger.transcript_sha256,
            quality=quality,
            claims=claim_result.claims,
            verification=verification,
            validated_facts=fact_result.valid_facts,
        )
        timings.record("rendering", started)
        quality = replace(quality, latencies_ms=timings.snapshot())
        summary = render_grounded_summary(
            context=context,
            transcript_sha256=ledger.transcript_sha256,
            quality=quality,
            claims=claim_result.claims,
            verification=verification,
            validated_facts=fact_result.valid_facts,
        )
        outcome = GroundedSummaryOutcome(
            transcript_sha256=ledger.transcript_sha256,
            summary=summary,
            quality=quality,
            validated_facts=fact_result.valid_facts,
            claims=claim_result.claims,
            verification=verification,
            versions={"engine": ENGINE_VERSION},
        )
        return self._write_artifact_safely(job_id, outcome)

    def _extract_all(
        self,
        chunks: Sequence[EvidenceChunk],
        context: SummaryContext,
        ledger: EvidenceLedger,
        timings: _StageTimings,
    ) -> tuple[tuple[Mapping[str, Any], ...], int]:
        started = time.perf_counter()
        payloads: list[tuple[int, Mapping[str, Any]]] = []
        errors = 0
        max_workers = max(1, min(_bounded_worker_count(self._config), len(chunks)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._extract_chunk, chunk, context, ledger): chunk
                for chunk in chunks
            }
            for future in as_completed(futures):
                chunk = futures[future]
                try:
                    expected_index = _chunk_index(chunk)
                    payloads.append(
                        (
                            expected_index,
                            _verify_extraction_payload_closure(
                                future.result(),
                                expected_chunk=chunk,
                                ledger=ledger,
                            ),
                        )
                    )
                except Exception:
                    errors += 1
        timings.record("extraction", started)
        ordered = tuple(sorted(payloads, key=lambda item: item[0]))
        return tuple(payload for _, payload in ordered), errors

    def _extract_chunk(
        self,
        chunk: EvidenceChunk,
        context: SummaryContext,
        ledger: EvidenceLedger,
    ) -> Mapping[str, Any]:
        return self._structured_call(
            system_prompt=FACT_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=render_fact_extraction_prompt(
                meeting_date=context.meeting_date,
                participants_csv=_participants_csv(context),
                project_hint=context.project_hint or "",
                glossary="",
                prior_context=context.prior_context,
                transcript_sha256=ledger.transcript_sha256,
                chunk_index=_chunk_index(chunk),
                chunk_text=_chunk_text(chunk),
            ),
            output_schema=FACT_EXTRACTION_SCHEMA,
        )

    def _synthesize(
        self,
        facts: Sequence[ValidatedFact],
        context: SummaryContext,
        ledger: EvidenceLedger,
    ) -> Mapping[str, Any]:
        return self._structured_call(
            system_prompt=GROUNDED_SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=render_grounded_synthesis_prompt(
                trusted_context=_trusted_context(context, ledger),
                validated_facts=_fact_records(facts),
            ),
            output_schema=GROUNDED_SYNTHESIS_SCHEMA,
        )

    def _verify(
        self,
        claims: Sequence[GroundedClaim],
        ledger: EvidenceLedger,
    ) -> Mapping[str, Any]:
        return self._structured_call(
            system_prompt=CLAIM_VERIFICATION_SYSTEM_PROMPT,
            user_prompt=render_claim_verification_prompt(
                claims=_claim_records(claims),
                evidence_excerpts=_selected_evidence_excerpts(ledger, claims),
            ),
            output_schema=CLAIM_VERIFICATION_SCHEMA,
        )

    def _review_outcome(
        self,
        *,
        context: SummaryContext,
        ledger: EvidenceLedger | None,
        reason: str,
        timings: _StageTimings,
        job_id: str,
        facts: Sequence[ValidatedFact] = (),
        claims: Sequence[GroundedClaim] = (),
        verification: VerificationResult | None = None,
        invalid_reference_count: int = 0,
        excluded_fact_count: int = 0,
    ) -> GroundedSummaryOutcome:
        quality = _failure_quality(
            reason=reason,
            config=self._config,
            timings=timings,
            verification=verification,
            invalid_reference_count=invalid_reference_count,
            excluded_fact_count=excluded_fact_count,
        )
        exact_verification = verification or VerificationResult()
        transcript_sha256 = ledger.transcript_sha256 if ledger is not None else ""
        started = time.perf_counter()
        summary = render_grounded_summary(
            context=context,
            transcript_sha256=transcript_sha256,
            quality=quality,
            claims=claims,
            verification=exact_verification,
            validated_facts=facts,
        )
        timings.record("rendering", started)
        quality = replace(quality, latencies_ms=timings.snapshot())
        summary = render_grounded_summary(
            context=context,
            transcript_sha256=transcript_sha256,
            quality=quality,
            claims=claims,
            verification=exact_verification,
            validated_facts=facts,
        )
        outcome = GroundedSummaryOutcome(
            transcript_sha256=transcript_sha256,
            summary=summary,
            quality=quality,
            validated_facts=tuple(facts),
            claims=tuple(claims),
            verification=exact_verification,
            versions={"engine": ENGINE_VERSION},
        )
        if ledger is None:
            return outcome
        return self._write_artifact_safely(job_id, outcome)

    def _write_artifact_safely(
        self,
        job_id: str,
        outcome: GroundedSummaryOutcome,
    ) -> GroundedSummaryOutcome:
        try:
            write_evidence_artifact(self._config.evidence_dir, job_id, outcome)
            return outcome
        except Exception:
            return replace(
                outcome,
                warnings=(*outcome.warnings, "artifact_write_failed"),
            )
