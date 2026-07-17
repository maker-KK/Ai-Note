from __future__ import annotations

import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Iterator, Sequence

from services.summary_grounding.config import SummaryGroundingConfig
from services.summary_grounding.models import (
    ClaimVerdict,
    GroundedClaim,
    VerificationResult,
)
from services.summary_grounding.quality import (
    GATE_REASON_ORDER,
    normalize_public_summary_quality,
    score_summary,
)
from services.summary_grounding.validation import apply_verdicts


def config(
    *,
    min_evidence_coverage: float = 0.90,
    min_critical_precision: float = 0.95,
    require_zero_contradictions: bool = True,
) -> SummaryGroundingConfig:
    return SummaryGroundingConfig(
        enabled=True,
        max_workers=4,
        min_evidence_coverage=min_evidence_coverage,
        min_critical_precision=min_critical_precision,
        require_zero_contradictions=require_zero_contradictions,
        evidence_dir=Path("logs/summary_evidence"),
    )


def claim(
    claim_id: str,
    section: str,
    *,
    evidence_ids: tuple[str, ...] = ("E000001",),
) -> GroundedClaim:
    return GroundedClaim(
        claim_id=claim_id,
        section=section,
        text=f"{claim_id} text",
        evidence_ids=evidence_ids,
    )


def claims_for_weight_10() -> tuple[GroundedClaim, ...]:
    return (
        claim("C000001", "one_line_summary", evidence_ids=("E000001",)),
        claim("C000002", "decisions", evidence_ids=("E000002",)),
        claim("C000003", "actions", evidence_ids=("E000003",)),
        claim("C000004", "topics", evidence_ids=("E000004",)),
        claim("C000005", "next_agenda", evidence_ids=("E000005",)),
    )


def verification(
    claims: Sequence[GroundedClaim],
    *,
    unsupported: set[str] | None = None,
    contradicted: set[str] | None = None,
    abstain: set[str] | None = None,
) -> VerificationResult:
    unsupported = unsupported or set()
    contradicted = contradicted or set()
    abstain = abstain or set()
    verdicts: list[ClaimVerdict] = []
    for grounded_claim in claims:
        if grounded_claim.claim_id in contradicted:
            verdict = "contradicted"
        elif grounded_claim.claim_id in unsupported:
            verdict = "unsupported"
        elif grounded_claim.claim_id in abstain:
            verdict = "abstain"
        else:
            verdict = "supported"
        verdicts.append(
            ClaimVerdict(
                claim_id=grounded_claim.claim_id,
                verdict=verdict,
                evidence_ids=grounded_claim.evidence_ids if verdict != "abstain" else (),
                reason=verdict,
            )
        )
    return VerificationResult(verdicts=tuple(verdicts))


class _SnapshotOnlyMapping(Mapping[str, object]):
    def __init__(self, values: Mapping[str, object]) -> None:
        self.values = dict(values)
        self.items_calls = 0

    def items(self) -> tuple[tuple[str, object], ...]:
        self.items_calls += 1
        if self.items_calls > 1:
            raise RuntimeError("raw_transcript SECRET")
        return tuple(self.values.items())

    def __getitem__(self, key: str) -> object:
        raise RuntimeError(f"unexpected repeated access: {key} raw_transcript SECRET")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("unexpected iteration raw_transcript SECRET")

    def __len__(self) -> int:
        return len(self.values)


class SummaryQualityTests(unittest.TestCase):
    def test_public_quality_normalization_takes_one_plain_atomic_snapshot(self) -> None:
        quality = score_summary(
            claims_for_weight_10(),
            verification(claims_for_weight_10()),
            config(),
            counters={},
            latencies_ms={"total": 12},
        )
        original = quality.as_dict()
        nested = _SnapshotOnlyMapping(original["latencies_ms"])
        outer_values = {**original, "latencies_ms": nested}
        outer = _SnapshotOnlyMapping(outer_values)

        snapshot = normalize_public_summary_quality(outer)

        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(outer.items_calls, 1)
        self.assertEqual(nested.items_calls, 1)
        self.assertIs(type(snapshot), dict)
        self.assertIs(type(snapshot["gate_reasons"]), list)
        self.assertIs(type(snapshot["latencies_ms"]), dict)
        self.assertEqual(snapshot["latencies_ms"], {"total": 12})
        self.assertEqual(outer.values, outer_values)
        self.assertIs(outer.values["latencies_ms"], nested)
        self.assertNotIn("SECRET", repr(snapshot))

    def test_public_quality_normalization_rejects_unknown_latency_before_sanitizing(self) -> None:
        quality = score_summary(
            claims_for_weight_10(),
            verification(claims_for_weight_10()),
            config(),
            counters={},
            latencies_ms={},
        ).as_dict()
        quality["latencies_ms"] = {"total": 1, "raw_transcript": 2}

        self.assertIsNone(normalize_public_summary_quality(quality))

    def test_weighted_evidence_and_support_precision_at_090_boundary_pass(self) -> None:
        weighted_claims = (
            claims_for_weight_10()[0],
            claims_for_weight_10()[1],
            claims_for_weight_10()[2],
            claim("C000004", "topics", evidence_ids=()),
            claims_for_weight_10()[4],
        )

        quality = score_summary(
            weighted_claims,
            verification(weighted_claims, unsupported={"C000004"}),
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertTrue(quality.gate_passed)
        self.assertEqual(quality.gate_reasons, ())
        self.assertAlmostEqual(quality.evidence_coverage, 0.90)
        self.assertAlmostEqual(quality.model_assisted_support_precision, 0.90)

    def test_critical_precision_at_095_boundary_passes(self) -> None:
        critical_claims = tuple(
            claim(f"C{index:06d}", "actions", evidence_ids=(f"E{index:06d}",))
            for index in range(1, 21)
        )

        quality = score_summary(
            critical_claims,
            verification(critical_claims, unsupported={"C000020"}),
            config(min_evidence_coverage=0.0),
            counters={},
            latencies_ms={},
        )

        self.assertTrue(quality.gate_passed)
        self.assertAlmostEqual(quality.critical_model_assisted_precision, 0.95)

    def test_gate_reasons_cover_below_thresholds_and_fixed_order(self) -> None:
        weighted_claims = (
            claim("C000001", "one_line_summary", evidence_ids=()),
            claim("C000002", "decisions", evidence_ids=("E000002",)),
            claim("C000003", "actions", evidence_ids=("E000003",)),
            claim("C000004", "topics", evidence_ids=("E000004",)),
            claim("C000005", "next_agenda", evidence_ids=("E000005",)),
        )

        quality = score_summary(
            weighted_claims,
            verification(
                weighted_claims,
                unsupported={"C000001", "C000002"},
                contradicted={"C000003"},
            ),
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertEqual(
            quality.gate_reasons,
            (
                "evidence_coverage_below_minimum",
                "support_precision_below_minimum",
                "critical_precision_below_minimum",
                "critical_or_summary_contradiction",
            ),
        )
        self.assertEqual(
            quality.gate_reasons,
            tuple(reason for reason in GATE_REASON_ORDER if reason in quality.gate_reasons),
        )

    def test_zero_claims_fail_closed(self) -> None:
        quality = score_summary(
            (),
            VerificationResult(),
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertFalse(quality.gate_passed)
        self.assertEqual(
            quality.gate_reasons,
            (
                "no_generated_claims",
                "evidence_coverage_below_minimum",
                "support_precision_below_minimum",
                "critical_precision_below_minimum",
            ),
        )
        self.assertEqual(quality.evidence_coverage, 0.0)
        self.assertEqual(quality.model_assisted_support_precision, 0.0)

    def test_no_critical_claims_require_supported_explicit_abstention(self) -> None:
        noncritical_claims = (
            claim("C000001", "one_line_summary"),
            claim("C000002", "topics"),
        )
        without_abstention = score_summary(
            noncritical_claims,
            verification(noncritical_claims),
            config(),
            counters={},
            latencies_ms={},
        )

        with_abstention_claims = (
            *noncritical_claims,
            claim("C000003", "abstentions"),
        )
        with_abstention = score_summary(
            with_abstention_claims,
            verification(with_abstention_claims),
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertEqual(
            without_abstention.gate_reasons,
            ("critical_precision_below_minimum",),
        )
        self.assertTrue(with_abstention.gate_passed)
        self.assertEqual(with_abstention.critical_model_assisted_precision, 1.0)

    def test_missing_verifier_entries_fail_closed_and_abstain_all_claims(self) -> None:
        grounded_claims = (
            claim("C000001", "one_line_summary"),
            claim("C000002", "decisions", evidence_ids=("E000002",)),
        )
        verifier = apply_verdicts(
            grounded_claims,
            {
                "schema_version": "claim-verification-v1",
                "verdicts": [
                    {
                        "claim_id": "C000001",
                        "verdict": "supported",
                        "evidence_ids": ["E000001"],
                        "rationale": "직접 언급",
                    }
                ],
            },
        )

        quality = score_summary(
            grounded_claims,
            verifier,
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertEqual(quality.abstention_count, 2)
        self.assertEqual(quality.reference_closure, 0.0)
        self.assertEqual(
            quality.gate_reasons,
            ("verification_fail_closed",),
        )

    def test_verifier_failure_abstains_all_claims(self) -> None:
        grounded_claims = (
            claim("C000001", "one_line_summary"),
            claim("C000002", "decisions", evidence_ids=("E000002",)),
        )
        verifier = apply_verdicts(
            grounded_claims,
            {"schema_version": "wrong", "verdicts": []},
        )

        quality = score_summary(
            grounded_claims,
            verifier,
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertEqual(quality.abstention_count, 2)
        self.assertEqual(quality.reference_closure, 0.0)
        self.assertIn("support_precision_below_minimum", quality.gate_reasons)

    def test_verification_fail_closed_forces_gate_failure_even_with_supported_verdicts(
        self,
    ) -> None:
        grounded_claims = claims_for_weight_10()
        verifier = VerificationResult(
            verdicts=tuple(
                ClaimVerdict(
                    claim_id=grounded_claim.claim_id,
                    verdict="supported",
                    evidence_ids=grounded_claim.evidence_ids,
                    reason="supported",
                )
                for grounded_claim in grounded_claims
            ),
            fail_closed=True,
        )

        quality = score_summary(
            grounded_claims,
            verifier,
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertFalse(quality.gate_passed)
        self.assertEqual(quality.gate_reasons, ("verification_fail_closed",))
        self.assertEqual(quality.reference_closure, 0.0)

    def test_verification_fail_closed_reason_keeps_fixed_order(self) -> None:
        grounded_claims = (
            claim("C000001", "one_line_summary", evidence_ids=()),
            claim("C000002", "decisions", evidence_ids=("E000002",)),
        )
        verifier = VerificationResult(
            verdicts=(
                ClaimVerdict("C000001", "abstain", (), "fail_closed"),
                ClaimVerdict("C000002", "contradicted", ("E000002",), "fail_closed"),
            ),
            fail_closed=True,
        )

        quality = score_summary(
            grounded_claims,
            verifier,
            config(),
            counters={},
            latencies_ms={},
        )

        self.assertEqual(
            quality.gate_reasons,
            tuple(reason for reason in GATE_REASON_ORDER if reason in quality.gate_reasons),
        )
        self.assertEqual(
            quality.gate_reasons,
            (
                "verification_fail_closed",
                "evidence_coverage_below_minimum",
                "support_precision_below_minimum",
                "critical_precision_below_minimum",
                "critical_or_summary_contradiction",
            ),
        )

    def test_contradiction_toggle(self) -> None:
        grounded_claims = (claim("C000001", "decisions"),)

        enforced = score_summary(
            grounded_claims,
            verification(grounded_claims, contradicted={"C000001"}),
            config(min_evidence_coverage=0.0, min_critical_precision=0.0),
            counters={},
            latencies_ms={},
        )
        allowed = score_summary(
            grounded_claims,
            verification(grounded_claims, contradicted={"C000001"}),
            config(
                min_evidence_coverage=0.0,
                min_critical_precision=0.0,
                require_zero_contradictions=False,
            ),
            counters={},
            latencies_ms={},
        )

        self.assertIn("critical_or_summary_contradiction", enforced.gate_reasons)
        self.assertNotIn("critical_or_summary_contradiction", allowed.gate_reasons)

    def test_quality_dict_excludes_raw_text_quotes_and_credentials(self) -> None:
        quality = score_summary(
            claims_for_weight_10(),
            verification(claims_for_weight_10()),
            config(),
            counters={
                "invalid_reference_count": 1,
                "raw_prompt": 999,
                "supporting_quote": 888,
                "auth.json": 777,
            },
            latencies_ms={
                "total": 10,
                "raw_response": 20,
                "credential_path": 30,
            },
        )

        quality_json = repr(quality.as_dict())
        self.assertNotIn("raw_prompt", quality_json)
        self.assertNotIn("raw_response", quality_json)
        self.assertNotIn("supporting_quote", quality_json)
        self.assertNotIn("credential_path", quality_json)
        self.assertNotIn("auth.json", quality_json)
        self.assertEqual(quality.as_dict()["invalid_reference_count"], 1)

    def test_quality_dict_allows_only_public_latency_stage_keys(self) -> None:
        allowed_latencies = {
            "ledger": 1,
            "chunking": 2,
            "extraction": 3,
            "fact_validation": 4,
            "synthesis": 5,
            "claim_validation": 6,
            "verification": 7,
            "rendering": 8,
            "artifact": 9,
            "total": 10,
        }
        unsafe_latencies = {
            **allowed_latencies,
            "access_token": 101,
            "api_key": 102,
            "secret": 103,
            "password": 104,
            "bearer": 105,
            "path": 106,
            "raw_prompt": 107,
            "custom_stage": 108,
        }
        quality = score_summary(
            claims_for_weight_10(),
            verification(claims_for_weight_10()),
            config(),
            counters={},
            latencies_ms=unsafe_latencies,
        )

        self.assertEqual(quality.as_dict()["latencies_ms"], allowed_latencies)
        self.assertEqual(quality.latencies_ms, allowed_latencies)
        quality_json = repr(quality.as_dict())
        for private_key in (
            "access_token",
            "api_key",
            "secret",
            "password",
            "bearer",
            "path",
            "raw_prompt",
            "custom_stage",
        ):
            self.assertNotIn(private_key, quality_json)

    def test_quality_latency_values_drop_negative_and_non_integer_values(self) -> None:
        scored = score_summary(
            claims_for_weight_10(),
            verification(claims_for_weight_10()),
            config(),
            counters={},
            latencies_ms={
                "ledger": -1,
                "chunking": 2.5,
                "extraction": "3",
                "fact_validation": True,
                "synthesis": None,
                "artifact": 4,
                "total": 0,
            },
        )
        unsafe_quality = type(scored)(
            **{
                **scored.as_dict(),
                "gate_reasons": tuple(scored.gate_reasons),
                "latencies_ms": {
                    "ledger": -1,
                    "chunking": 2.5,
                    "extraction": "3",
                    "fact_validation": True,
                    "synthesis": None,
                    "artifact": 4,
                    "total": 0,
                },
            }
        )

        self.assertEqual(scored.as_dict()["latencies_ms"], {"artifact": 4, "total": 0})
        self.assertEqual(unsafe_quality.as_dict()["latencies_ms"], {"artifact": 4, "total": 0})


if __name__ == "__main__":
    unittest.main()
