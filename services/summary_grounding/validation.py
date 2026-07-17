"""Deterministic validation for grounded summary model output."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date, timedelta
from typing import Any, Mapping, Sequence

from services.summary_grounding.evidence import normalize_evidence_text
from services.summary_grounding.models import (
    ClaimValidationResult,
    ClaimVerdict,
    EvidenceLedger,
    EvidenceUnit,
    FactValidationResult,
    GroundedClaim,
    SummaryContext,
    ValidatedFact,
    VerificationResult,
)


FACT_SCHEMA_VERSION = "grounded-facts-v1"
SYNTHESIS_SCHEMA_VERSION = "grounded-synthesis-v1"
VERIFICATION_SCHEMA_VERSION = "claim-verification-v1"

FACT_CATEGORIES = frozenset(
    {"context", "discussion", "decision", "action", "next_agenda"}
)
PRIORITIES = frozenset({"높음", "중간", "낮음"})
VERDICTS = frozenset({"supported", "unsupported", "contradicted", "abstain"})
_CRITICAL_SECTIONS = frozenset({"one_line_summary", "decisions", "actions"})
_FACT_ID_RE = re.compile(r"^F[0-9]{6}$")
_CLAIM_ID_RE = re.compile(r"^C[0-9]{6}$")
_EVIDENCE_ID_RE = re.compile(r"^E[0-9]{6}$")
_OWNER_CONTEXT_FIELDS = frozenset({"participants"})
_MEETING_DATE_CONTEXT_FIELD = "meeting_date"
_MEETING_DATE_CONTEXT_FIELDS = frozenset({_MEETING_DATE_CONTEXT_FIELD})
_PROVENANCE_REQUIRED_FIELDS = (
    "source",
    "derivation",
    "evidence_ids",
    "trusted_context_fields",
)


def _normalized(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return normalize_evidence_text(value)


def _parse_iso_date(value: object) -> str | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return None


def _date_from_relative(text: str, meeting_date: str) -> str | None:
    try:
        base = date.fromisoformat(meeting_date)
    except ValueError:
        return None

    normalized = _normalized(text)
    offsets = (
        ("모레", 2),
        ("내일", 1),
        ("오늘", 0),
        ("다음 주", 7),
        ("다음주", 7),
    )
    for marker, offset in offsets:
        if marker in normalized:
            return (base + timedelta(days=offset)).isoformat()
    return None


def _ledger_maps(
    ledger: EvidenceLedger,
) -> tuple[dict[str, EvidenceUnit], dict[str, int]]:
    by_id = {unit.evidence_id: unit for unit in ledger.units}
    order = {unit.evidence_id: index for index, unit in enumerate(ledger.units)}
    return by_id, order


def _sort_evidence_ids(
    evidence_ids: Sequence[str],
    ledger_order: Mapping[str, int],
) -> tuple[str, ...]:
    return tuple(
        sorted(
            set(evidence_ids),
            key=lambda evidence_id: (ledger_order.get(evidence_id, 10**9), evidence_id),
        )
    )


def _quote_is_supported(
    quote: object,
    evidence_ids: Sequence[str],
    by_id: Mapping[str, EvidenceUnit],
) -> bool:
    if not isinstance(quote, str) or not quote.strip():
        return False
    if not evidence_ids or any(evidence_id not in by_id for evidence_id in evidence_ids):
        return False
    joined = " ".join(by_id[evidence_id].text for evidence_id in evidence_ids)
    return normalize_evidence_text(quote) in normalize_evidence_text(joined)


def _evidence_text(
    evidence_ids: Sequence[str],
    by_id: Mapping[str, EvidenceUnit],
) -> str:
    return " ".join(by_id[evidence_id].text for evidence_id in evidence_ids)


def _provenance(raw: object) -> Mapping[str, Any]:
    return raw if isinstance(raw, Mapping) else {}


def _provenance_evidence_ids(raw: Mapping[str, Any]) -> tuple[str, ...]:
    evidence_ids = raw.get("evidence_ids", ())
    if not isinstance(evidence_ids, Sequence) or isinstance(evidence_ids, (str, bytes)):
        return ()
    return tuple(str(evidence_id) for evidence_id in evidence_ids)


def _provenance_context_fields(raw: Mapping[str, Any]) -> tuple[str, ...]:
    fields = raw.get("trusted_context_fields", ())
    if not isinstance(fields, Sequence) or isinstance(fields, (str, bytes)):
        return ()
    return tuple(str(field) for field in fields)


def _field_list(fields: Sequence[str]) -> str:
    return ",".join(sorted(set(fields)))


def _validate_provenance_reference(
    *,
    fact_id: str,
    field_name: str,
    raw: Mapping[str, Any],
    fact_evidence_ids: tuple[str, ...],
    by_id: Mapping[str, EvidenceUnit],
    require_evidence: bool,
    allowed_context_fields: frozenset[str],
    required_context_fields: frozenset[str],
    allowed_derivations: Mapping[str, frozenset[str]],
    missing_context_reason: str | None = None,
) -> tuple[bool, str | None]:
    if "source" not in raw:
        return False, f"fact:{fact_id}:{field_name}_provenance_missing_source"

    for required_field in _PROVENANCE_REQUIRED_FIELDS[1:]:
        if required_field not in raw:
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_missing_field:{required_field}",
            )

    source = raw.get("source")
    derivation = raw.get("derivation")
    evidence_ids = _provenance_evidence_ids(raw)
    trusted_context_fields = _provenance_context_fields(raw)

    if source == "absent":
        if evidence_ids or trusted_context_fields:
            return False, f"fact:{fact_id}:{field_name}_provenance_absent_must_be_empty"
        if derivation not in allowed_derivations.get("absent", frozenset({"none"})):
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_invalid_derivation:{derivation}",
            )
        return True, None

    if source == "evidence":
        if trusted_context_fields:
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_context_fields_not_allowed:{_field_list(trusted_context_fields)}",
            )
        if derivation not in allowed_derivations.get("evidence", frozenset({"direct"})):
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_invalid_derivation:{derivation}",
            )

    if source == "trusted_context":
        if derivation not in allowed_derivations.get("trusted_context", frozenset()):
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_invalid_derivation:{derivation}",
            )

    if require_evidence and not evidence_ids:
        return False, f"fact:{fact_id}:{field_name}_provenance_missing_evidence"

    fact_evidence_id_set = set(fact_evidence_ids)
    for evidence_id in evidence_ids:
        if not _EVIDENCE_ID_RE.match(evidence_id):
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_invalid_evidence_id:{evidence_id}",
            )
        if evidence_id not in by_id:
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_unknown_evidence:{evidence_id}",
            )
        if evidence_id not in fact_evidence_id_set:
            return (
                False,
                f"fact:{fact_id}:{field_name}_provenance_evidence_not_in_fact:{evidence_id}",
            )

    if source == "trusted_context":
        trusted_context_field_set = set(trusted_context_fields)
        missing_fields = required_context_fields - trusted_context_field_set
        if missing_fields:
            return (
                False,
                missing_context_reason
                or f"fact:{fact_id}:{field_name}_trusted_context_missing_fields",
            )
        unapproved_fields = trusted_context_field_set - allowed_context_fields
        if unapproved_fields:
            return (
                False,
                f"fact:{fact_id}:{field_name}_trusted_context_unapproved_fields:{_field_list(tuple(unapproved_fields))}",
            )

    return True, None


def _confidence(value: object) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if parsed < 0.0:
        return 0.0
    if parsed > 1.0:
        return 1.0
    return parsed


def _fact_identity(fact: ValidatedFact) -> tuple[str, str, str, str, str]:
    return (
        fact.category,
        normalize_evidence_text(fact.statement),
        _normalized(fact.owner_name),
        fact.due_date or "",
        fact.priority or "",
    )


def _representative_key(fact: ValidatedFact) -> tuple[int, int, str]:
    return (fact.chunk_index, fact.fact_index, fact.fact_id)


def _dedupe_facts(
    facts: Sequence[ValidatedFact],
    ledger_order: Mapping[str, int],
) -> tuple[tuple[ValidatedFact, ...], int]:
    groups: dict[tuple[str, str, str, str, str], list[ValidatedFact]] = {}
    for fact in facts:
        groups.setdefault(_fact_identity(fact), []).append(fact)

    deduped: list[ValidatedFact] = []
    duplicate_count = 0
    for group in groups.values():
        duplicate_count += len(group) - 1
        representative = min(group, key=_representative_key)
        evidence_ids = _sort_evidence_ids(
            [evidence_id for fact in group for evidence_id in fact.evidence_ids],
            ledger_order,
        )
        source_fact_ids = tuple(sorted({fact.fact_id for fact in group}))
        confidence = max(fact.confidence for fact in group)
        deduped.append(
            replace(
                representative,
                source_fact_ids=source_fact_ids,
                evidence_ids=evidence_ids,
                confidence=confidence,
                statement=normalize_evidence_text(representative.statement),
            )
        )

    return tuple(sorted(deduped, key=_representative_key)), duplicate_count


def validate_extracted_facts(
    payloads: Sequence[object],
    ledger: EvidenceLedger,
    context: SummaryContext,
) -> FactValidationResult:
    by_id, ledger_order = _ledger_maps(ledger)
    valid_facts: list[ValidatedFact] = []
    reasons: list[str] = []
    invalid_payload_count = 0
    invalid_schema_count = 0
    invalid_hash_count = 0
    invalid_reference_count = 0
    invalid_quote_count = 0
    invalid_field_count = 0
    invalid_provenance_count = 0

    for payload_index, payload in enumerate(payloads):
        if not isinstance(payload, Mapping):
            invalid_payload_count += 1
            invalid_schema_count += 1
            reasons.append(f"payload[{payload_index}]:invalid_payload")
            continue

        schema_version = payload.get("schema_version")
        if schema_version != FACT_SCHEMA_VERSION:
            invalid_payload_count += 1
            invalid_schema_count += 1
            reasons.append(f"payload[{payload_index}]:schema_version:{schema_version}")
            continue

        payload_chunk_index = payload.get("chunk_index")
        if not isinstance(payload_chunk_index, int) or payload_chunk_index < 1:
            invalid_payload_count += 1
            invalid_schema_count += 1
            reasons.append(f"payload[{payload_index}]:chunk_index")
            continue

        if payload.get("transcript_sha256") != ledger.transcript_sha256:
            invalid_payload_count += 1
            invalid_hash_count += 1
            reasons.append(f"payload[{payload_index}]:transcript_sha256")
            continue

        facts = payload.get("facts")
        if not isinstance(facts, Sequence) or isinstance(facts, (str, bytes)):
            invalid_payload_count += 1
            invalid_schema_count += 1
            reasons.append(f"payload[{payload_index}]:facts")
            continue

        for raw_fact in facts:
            if not isinstance(raw_fact, Mapping):
                invalid_field_count += 1
                reasons.append("fact:<unknown>:invalid_fact")
                continue

            fact_id = raw_fact.get("fact_id")
            fact_id_text = str(fact_id) if fact_id is not None else "<missing>"
            fact_failed = False

            if not isinstance(fact_id, str) or not _FACT_ID_RE.match(fact_id):
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_fact_id")

            category = raw_fact.get("category")
            if category not in FACT_CATEGORIES:
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_category:{category}")

            statement = raw_fact.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_statement")

            chunk_index = raw_fact.get("chunk_index")
            fact_index = raw_fact.get("fact_index")
            if not isinstance(chunk_index, int) or chunk_index < 1:
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_chunk_index")
            if not isinstance(fact_index, int) or fact_index < 1:
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_fact_index")

            priority = raw_fact.get("priority")
            if priority is not None and priority not in PRIORITIES:
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_priority:{priority}")

            due_date = raw_fact.get("due_date")
            parsed_due_date = _parse_iso_date(due_date)
            if due_date is not None and parsed_due_date is None:
                invalid_field_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:invalid_due_date:{due_date}")

            raw_evidence_ids = raw_fact.get("evidence_ids")
            evidence_ids = (
                tuple(raw_evidence_ids)
                if isinstance(raw_evidence_ids, Sequence)
                and not isinstance(raw_evidence_ids, (str, bytes))
                else ()
            )
            reference_failed = False
            if not evidence_ids:
                invalid_reference_count += 1
                reference_failed = True
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:missing_evidence")
            else:
                unknown_ids = sorted(
                    {
                        evidence_id
                        for evidence_id in evidence_ids
                        if evidence_id not in by_id
                    }
                )
                if unknown_ids:
                    invalid_reference_count += len(unknown_ids)
                    reference_failed = True
                    fact_failed = True
                    for evidence_id in unknown_ids:
                        reasons.append(
                            f"fact:{fact_id_text}:unknown_evidence:{evidence_id}"
                        )

            quote = raw_fact.get("supporting_quote")
            if not reference_failed and not _quote_is_supported(quote, evidence_ids, by_id):
                invalid_quote_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:unsupported_quote")

            evidence_text = (
                _evidence_text(evidence_ids, by_id) if not reference_failed else ""
            )
            owner_name = raw_fact.get("owner_name")
            owner_provenance_present = "owner_provenance" in raw_fact
            owner_provenance = _provenance(raw_fact.get("owner_provenance"))
            if owner_name is not None:
                if not isinstance(owner_name, str) or not owner_name.strip():
                    invalid_field_count += 1
                    fact_failed = True
                    reasons.append(f"fact:{fact_id_text}:invalid_owner")
                else:
                    owner_source = owner_provenance.get("source")
                    reference_ok, reference_reason = _validate_provenance_reference(
                        fact_id=fact_id_text,
                        field_name="owner",
                        raw=owner_provenance,
                        fact_evidence_ids=evidence_ids,
                        by_id=by_id,
                        require_evidence=owner_source == "evidence",
                        allowed_context_fields=_OWNER_CONTEXT_FIELDS
                        if owner_source == "trusted_context"
                        else frozenset(),
                        required_context_fields=_OWNER_CONTEXT_FIELDS
                        if owner_source == "trusted_context"
                        else frozenset(),
                        allowed_derivations={
                            "absent": frozenset({"none"}),
                            "evidence": frozenset({"direct"}),
                            "trusted_context": frozenset({"direct"}),
                        },
                        missing_context_reason=(
                            f"fact:{fact_id_text}:owner_trusted_context_missing_fields"
                        ),
                    )
                    if not reference_ok:
                        invalid_provenance_count += 1
                        fact_failed = True
                        reasons.append(str(reference_reason))
                    elif owner_source == "evidence":
                        owner_evidence_text = _evidence_text(
                            _provenance_evidence_ids(owner_provenance),
                            by_id,
                        )
                        if (
                            owner_provenance.get("derivation") != "direct"
                            or _normalized(owner_name) not in _normalized(owner_evidence_text)
                        ):
                            invalid_provenance_count += 1
                            fact_failed = True
                            reasons.append(f"fact:{fact_id_text}:owner_not_in_evidence")
                    elif owner_source == "trusted_context":
                        trusted_fields = set(_provenance_context_fields(owner_provenance))
                        if not trusted_fields & _OWNER_CONTEXT_FIELDS:
                            invalid_provenance_count += 1
                            fact_failed = True
                            reasons.append(
                                f"fact:{fact_id_text}:owner_trusted_context_missing_fields"
                            )
                        elif _normalized(owner_name) not in {
                            _normalized(participant)
                            for participant in context.participants
                        }:
                            invalid_provenance_count += 1
                            fact_failed = True
                            reasons.append(
                                f"fact:{fact_id_text}:owner_not_in_trusted_context"
                            )
                    else:
                        invalid_provenance_count += 1
                        fact_failed = True
                        reasons.append(f"fact:{fact_id_text}:owner_not_in_evidence")
            elif not owner_provenance_present:
                invalid_provenance_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:owner_provenance_missing")
            elif owner_provenance.get("source") in (None, "absent"):
                reference_ok, reference_reason = _validate_provenance_reference(
                    fact_id=fact_id_text,
                    field_name="owner",
                    raw=owner_provenance,
                    fact_evidence_ids=evidence_ids,
                    by_id=by_id,
                    require_evidence=False,
                    allowed_context_fields=frozenset(),
                    required_context_fields=frozenset(),
                    allowed_derivations={"absent": frozenset({"none"})},
                )
                if not reference_ok:
                    invalid_provenance_count += 1
                    fact_failed = True
                    reasons.append(str(reference_reason))
            elif owner_provenance.get("source") not in (None, "absent"):
                invalid_provenance_count += 1
                fact_failed = True
                reasons.append(f"fact:{fact_id_text}:owner_provenance_without_owner")

            due_date_provenance_present = "due_date_provenance" in raw_fact
            due_date_provenance = _provenance(raw_fact.get("due_date_provenance"))
            if parsed_due_date is not None:
                due_source = due_date_provenance.get("source")
                due_derivation = due_date_provenance.get("derivation")
                reference_ok, reference_reason = _validate_provenance_reference(
                    fact_id=fact_id_text,
                    field_name="due_date",
                    raw=due_date_provenance,
                    fact_evidence_ids=evidence_ids,
                    by_id=by_id,
                    require_evidence=due_source == "evidence"
                    or due_derivation == "meeting_date_relative",
                    allowed_context_fields=_MEETING_DATE_CONTEXT_FIELDS
                    if due_source == "trusted_context"
                    else frozenset(),
                    required_context_fields=_MEETING_DATE_CONTEXT_FIELDS
                    if due_source == "trusted_context"
                    else frozenset(),
                    allowed_derivations={
                        "absent": frozenset({"none"}),
                        "evidence": frozenset({"direct"}),
                        "trusted_context": frozenset({"meeting_date_relative"}),
                    },
                    missing_context_reason=(
                        f"fact:{fact_id_text}:due_date_trusted_context_missing_meeting_date"
                    ),
                )
                if not reference_ok:
                    invalid_provenance_count += 1
                    fact_failed = True
                    reasons.append(str(reference_reason))
                if (
                    reference_ok
                    and due_source == "evidence"
                    and due_derivation == "direct"
                ):
                    due_evidence_text = _evidence_text(
                        _provenance_evidence_ids(due_date_provenance),
                        by_id,
                    )
                    if parsed_due_date not in _normalized(due_evidence_text):
                        invalid_provenance_count += 1
                        fact_failed = True
                        reasons.append(f"fact:{fact_id_text}:due_date_not_in_evidence")
                elif (
                    reference_ok
                    and due_source == "trusted_context"
                    and due_derivation == "meeting_date_relative"
                ):
                    if _MEETING_DATE_CONTEXT_FIELD not in _provenance_context_fields(
                        due_date_provenance
                    ):
                        invalid_provenance_count += 1
                        fact_failed = True
                        reasons.append(
                            f"fact:{fact_id_text}:due_date_trusted_context_missing_meeting_date"
                        )
                    else:
                        relative_evidence_text = _evidence_text(
                            _provenance_evidence_ids(due_date_provenance),
                            by_id,
                        )
                        if (
                            _date_from_relative(relative_evidence_text, context.meeting_date)
                            != parsed_due_date
                        ):
                            invalid_provenance_count += 1
                            fact_failed = True
                            reasons.append(
                                f"fact:{fact_id_text}:due_date_relative_evidence_missing"
                            )
                elif reference_ok:
                    invalid_provenance_count += 1
                    fact_failed = True
                    reasons.append(f"fact:{fact_id_text}:due_date_not_in_evidence")
            elif due_date is None:
                if not due_date_provenance_present:
                    invalid_provenance_count += 1
                    fact_failed = True
                    reasons.append(f"fact:{fact_id_text}:due_date_provenance_missing")
                elif due_date_provenance.get("source") in (None, "absent"):
                    reference_ok, reference_reason = _validate_provenance_reference(
                        fact_id=fact_id_text,
                        field_name="due_date",
                        raw=due_date_provenance,
                        fact_evidence_ids=evidence_ids,
                        by_id=by_id,
                        require_evidence=False,
                        allowed_context_fields=frozenset(),
                        required_context_fields=frozenset(),
                        allowed_derivations={"absent": frozenset({"none"})},
                    )
                    if not reference_ok:
                        invalid_provenance_count += 1
                        fact_failed = True
                        reasons.append(str(reference_reason))
                elif due_date_provenance.get("source") is not None:
                    invalid_provenance_count += 1
                    fact_failed = True
                    reasons.append(
                        f"fact:{fact_id_text}:due_date_provenance_without_due_date"
                    )

            if fact_failed:
                continue

            valid_facts.append(
                ValidatedFact(
                    fact_id=fact_id,
                    source_fact_ids=(fact_id,),
                    category=str(category),
                    statement=normalize_evidence_text(str(statement)),
                    evidence_ids=_sort_evidence_ids(evidence_ids, ledger_order),
                    supporting_quote=normalize_evidence_text(str(quote)),
                    owner_name=owner_name if isinstance(owner_name, str) else None,
                    due_date=parsed_due_date,
                    priority=priority if isinstance(priority, str) else None,
                    confidence=_confidence(raw_fact.get("confidence")),
                    chunk_index=int(chunk_index),
                    fact_index=int(fact_index),
                    owner_provenance=dict(owner_provenance),
                    due_date_provenance=dict(due_date_provenance),
                )
            )

    deduped_facts, duplicate_fact_count = _dedupe_facts(valid_facts, ledger_order)
    return FactValidationResult(
        valid_facts=deduped_facts,
        invalid_payload_count=invalid_payload_count,
        invalid_schema_count=invalid_schema_count,
        invalid_hash_count=invalid_hash_count,
        invalid_reference_count=invalid_reference_count,
        invalid_quote_count=invalid_quote_count,
        invalid_field_count=invalid_field_count,
        invalid_provenance_count=invalid_provenance_count,
        duplicate_fact_count=duplicate_fact_count,
        reasons=tuple(reasons),
    )


def _claim_entries(payload: Mapping[str, Any]) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    entries: list[tuple[str, Mapping[str, Any]]] = []
    one_line_summary = payload.get("one_line_summary")
    if isinstance(one_line_summary, Mapping):
        entries.append(("one_line_summary", one_line_summary))

    for section in ("topics", "decisions", "actions", "next_agenda", "abstentions"):
        raw_claims = payload.get(section, ())
        if not isinstance(raw_claims, Sequence) or isinstance(raw_claims, (str, bytes)):
            continue
        for raw_claim in raw_claims:
            if isinstance(raw_claim, Mapping):
                entries.append((section, raw_claim))
    return tuple(entries)


def _section_expected_category(section: str) -> str | None:
    return {
        "decisions": "decision",
        "actions": "action",
        "next_agenda": "next_agenda",
    }.get(section)


def _claim_text(section: str, raw_claim: Mapping[str, Any]) -> str:
    key = "task" if section == "actions" else "text"
    value = raw_claim.get(key)
    return normalize_evidence_text(value) if isinstance(value, str) else ""


def _action_key(raw_claim: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        _normalized(raw_claim.get("task")),
        _normalized(raw_claim.get("owner_name")),
        str(raw_claim.get("due_date") or ""),
        str(raw_claim.get("priority") or ""),
    )


def validate_synthesis(
    payload: object,
    facts: tuple[ValidatedFact, ...],
    ledger: EvidenceLedger,
) -> ClaimValidationResult:
    reasons: list[str] = []
    if not isinstance(payload, Mapping):
        return ClaimValidationResult(
            invalid_payload_count=1,
            reasons=("payload:invalid_payload",),
        )

    if payload.get("schema_version") != SYNTHESIS_SCHEMA_VERSION:
        return ClaimValidationResult(
            invalid_payload_count=1,
            reasons=(f"payload:schema_version:{payload.get('schema_version')}",),
        )

    metadata = payload.get("trusted_meeting_metadata")
    if not isinstance(metadata, Mapping) or metadata.get("transcript_sha256") != ledger.transcript_sha256:
        return ClaimValidationResult(
            invalid_payload_count=1,
            reasons=("payload:transcript_sha256",),
        )

    _, ledger_order = _ledger_maps(ledger)
    valid_evidence_ids = {
        evidence_id for fact in facts for evidence_id in fact.evidence_ids
    }
    evidence_categories: dict[str, set[str]] = {}
    for fact in facts:
        for evidence_id in fact.evidence_ids:
            evidence_categories.setdefault(evidence_id, set()).add(fact.category)

    entries = _claim_entries(payload)
    claim_id_counts: dict[str, int] = {}
    for _, raw_claim in entries:
        claim_id = raw_claim.get("claim_id")
        if isinstance(claim_id, str):
            claim_id_counts[claim_id] = claim_id_counts.get(claim_id, 0) + 1

    duplicate_claim_ids = {
        claim_id for claim_id, count in claim_id_counts.items() if count > 1
    }
    duplicate_claim_id_count = 0
    emitted_duplicate_claims: set[str] = set()
    invalid_reference_count = 0
    invalid_field_count = 0
    duplicate_action_count = 0
    section_mismatch_count = 0
    action_keys: set[tuple[str, str, str, str]] = set()
    claims: list[GroundedClaim] = []

    for section, raw_claim in entries:
        claim_id = raw_claim.get("claim_id")
        claim_id_text = str(claim_id) if claim_id is not None else "<missing>"
        if not isinstance(claim_id, str) or not _CLAIM_ID_RE.match(claim_id):
            reasons.append(f"claim:{claim_id_text}:invalid_claim_id")
            continue

        if claim_id in duplicate_claim_ids:
            if claim_id not in emitted_duplicate_claims:
                emitted_duplicate_claims.add(claim_id)
                duplicate_claim_id_count += 1
                reasons.append(f"claim:{claim_id}:duplicate_claim_id")
            continue

        raw_evidence_ids = raw_claim.get("evidence_ids")
        evidence_ids = (
            tuple(raw_evidence_ids)
            if isinstance(raw_evidence_ids, Sequence)
            and not isinstance(raw_evidence_ids, (str, bytes))
            else ()
        )
        unknown_ids = sorted(
            {
                evidence_id
                for evidence_id in evidence_ids
                if evidence_id not in valid_evidence_ids
            }
        )
        if not evidence_ids:
            invalid_reference_count += 1
            reasons.append(f"claim:{claim_id}:missing_evidence")
            continue
        if unknown_ids:
            invalid_reference_count += len(unknown_ids)
            for evidence_id in unknown_ids:
                reasons.append(f"claim:{claim_id}:unknown_evidence:{evidence_id}")
            continue

        expected_category = _section_expected_category(section)
        if expected_category is not None and not any(
            expected_category in evidence_categories.get(evidence_id, set())
            for evidence_id in evidence_ids
        ):
            section_mismatch_count += 1
            reasons.append(f"claim:{claim_id}:section_mismatch:{section}")
            continue

        if section == "actions":
            raw_due_date = raw_claim.get("due_date")
            parsed_due_date = _parse_iso_date(raw_due_date)
            if raw_due_date is not None and parsed_due_date is None:
                invalid_field_count += 1
                reasons.append(f"claim:{claim_id}:invalid_due_date:{raw_due_date}")
                continue
            raw_priority = raw_claim.get("priority")
            if raw_priority is not None and raw_priority not in PRIORITIES:
                invalid_field_count += 1
                reasons.append(f"claim:{claim_id}:invalid_priority:{raw_priority}")
                continue

            action_key = _action_key(raw_claim)
            if action_key in action_keys:
                duplicate_action_count += 1
                reasons.append(f"claim:{claim_id}:duplicate_action")
                continue
            action_keys.add(action_key)

        claims.append(
            GroundedClaim(
                claim_id=claim_id,
                section=section,
                text=_claim_text(section, raw_claim),
                evidence_ids=_sort_evidence_ids(evidence_ids, ledger_order),
                owner_name=raw_claim.get("owner_name")
                if isinstance(raw_claim.get("owner_name"), str)
                else None,
                due_date=_parse_iso_date(raw_claim.get("due_date")),
                priority=raw_claim.get("priority")
                if raw_claim.get("priority") in PRIORITIES
                else None,
            )
        )

    return ClaimValidationResult(
        claims=tuple(claims),
        invalid_reference_count=invalid_reference_count,
        invalid_field_count=invalid_field_count,
        duplicate_claim_id_count=duplicate_claim_id_count,
        duplicate_action_count=duplicate_action_count,
        section_mismatch_count=section_mismatch_count,
        reasons=tuple(reasons),
    )


def _abstain_all(
    claims: tuple[GroundedClaim, ...],
    reasons: Sequence[str],
    *,
    fail_closed: bool,
) -> VerificationResult:
    return VerificationResult(
        verdicts=tuple(
            ClaimVerdict(
                claim_id=claim.claim_id,
                verdict="abstain",
                evidence_ids=(),
                reason="fail_closed" if fail_closed else "abstain",
            )
            for claim in claims
        ),
        fail_closed=fail_closed,
        critical_failure_count=0,
        reasons=tuple(reasons),
    )


def _normalized_verdict(value: object) -> str | None:
    if value in VERDICTS:
        return str(value)
    return None


def apply_verdicts(
    claims: tuple[GroundedClaim, ...],
    payload: object,
) -> VerificationResult:
    if not isinstance(payload, Mapping):
        return _abstain_all(
            claims,
            ("verifier:invalid_payload",),
            fail_closed=True,
        )

    if payload.get("schema_version") != VERIFICATION_SCHEMA_VERSION:
        return _abstain_all(
            claims,
            (f"verifier:schema_version:{payload.get('schema_version')}",),
            fail_closed=True,
        )

    raw_verdicts = payload.get("verdicts")
    if not isinstance(raw_verdicts, Sequence) or isinstance(raw_verdicts, (str, bytes)):
        return _abstain_all(claims, ("verifier:verdicts",), fail_closed=True)

    expected_ids = tuple(claim.claim_id for claim in claims)
    expected_id_set = set(expected_ids)
    verdict_by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_ids: set[str] = set()
    extra_ids: set[str] = set()
    for raw_verdict in raw_verdicts:
        if not isinstance(raw_verdict, Mapping):
            continue
        claim_id = raw_verdict.get("claim_id")
        if not isinstance(claim_id, str):
            continue
        if claim_id not in expected_id_set:
            extra_ids.add(claim_id)
            continue
        if claim_id in verdict_by_id:
            duplicate_ids.add(claim_id)
            continue
        verdict_by_id[claim_id] = raw_verdict

    missing_ids = [claim_id for claim_id in expected_ids if claim_id not in verdict_by_id]
    mismatch_reasons: list[str] = []
    if missing_ids:
        mismatch_reasons.append(f"verifier:missing_claim_ids:{','.join(missing_ids)}")
    if extra_ids:
        mismatch_reasons.append(
            f"verifier:extra_claim_ids:{','.join(sorted(extra_ids))}"
        )
    if duplicate_ids:
        mismatch_reasons.append(
            f"verifier:duplicate_claim_ids:{','.join(sorted(duplicate_ids))}"
        )
    if mismatch_reasons:
        return _abstain_all(claims, mismatch_reasons, fail_closed=True)

    reasons: list[str] = []
    reasons.extend(mismatch_reasons)
    verdicts: list[ClaimVerdict] = []
    critical_failure_count = 0
    for claim in claims:
        raw_verdict = verdict_by_id.get(claim.claim_id)
        if raw_verdict is None:
            verdicts.append(
                ClaimVerdict(
                    claim_id=claim.claim_id,
                    verdict="abstain",
                    evidence_ids=(),
                    reason="missing_verdict",
                )
            )
            continue
        verdict = _normalized_verdict(raw_verdict.get("verdict"))
        raw_evidence_ids = raw_verdict.get("evidence_ids")
        evidence_ids = (
            tuple(raw_evidence_ids)
            if isinstance(raw_evidence_ids, Sequence)
            and not isinstance(raw_evidence_ids, (str, bytes))
            else ()
        )
        closed_evidence_ids = tuple(
            evidence_id for evidence_id in evidence_ids if evidence_id in claim.evidence_ids
        )

        if verdict is None:
            verdict = "abstain"
            reason = "invalid_verdict"
            reasons.append(f"verdict:{claim.claim_id}:invalid_verdict")
        elif verdict != "abstain" and (
            not evidence_ids or len(closed_evidence_ids) != len(evidence_ids)
        ):
            verdict = "abstain"
            reason = "evidence_not_in_claim"
            reasons.append(f"verdict:{claim.claim_id}:evidence_not_in_claim")
        else:
            reason = str(raw_verdict.get("rationale") or verdict)

        if verdict in {"unsupported", "contradicted"} and claim.section in _CRITICAL_SECTIONS:
            critical_failure_count += 1

        verdicts.append(
            ClaimVerdict(
                claim_id=claim.claim_id,
                verdict=verdict,
                evidence_ids=tuple(closed_evidence_ids),
                reason=reason,
            )
        )

    return VerificationResult(
        verdicts=tuple(verdicts),
        fail_closed=False,
        critical_failure_count=critical_failure_count,
        reasons=tuple(reasons),
    )
