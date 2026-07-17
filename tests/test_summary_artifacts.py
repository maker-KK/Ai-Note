from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from services.summary_grounding.artifacts import write_evidence_artifact
from services.summary_grounding.models import (
    ClaimVerdict,
    GroundedClaim,
    GroundedSummaryOutcome,
    SummaryQuality,
    ValidatedFact,
    VerificationResult,
)


TRANSCRIPT_SHA = "b" * 64


def passing_quality() -> SummaryQuality:
    return SummaryQuality(
        enabled=True,
        schema_version="summary-quality-v1",
        gate_passed=True,
        gate_reasons=(),
        reference_closure=1.0,
        evidence_coverage=1.0,
        critical_citation_coverage=1.0,
        model_assisted_support_precision=1.0,
        critical_model_assisted_precision=1.0,
        invalid_reference_count=0,
        excluded_fact_count=0,
        unsupported_action_count=0,
        contradiction_count=0,
        abstention_count=0,
        latencies_ms={"total": 12, "raw_prompt": 99, "auth_path": 88},
    )


def outcome_with_secret_transcript() -> GroundedSummaryOutcome:
    return GroundedSummaryOutcome(
        transcript_sha256=TRANSCRIPT_SHA,
        summary={
            "page_body_markdown": "FULL_PRIVATE_TRANSCRIPT must not be copied",
            "labels": ["internal-only"],
        },
        quality=passing_quality(),
        validated_facts=(
            ValidatedFact(
                fact_id="F000001",
                source_fact_ids=("F000001",),
                category="decision",
                statement="A안 채택 결정",
                evidence_ids=("E000001",),
                supporting_quote="A안을 채택하기로 함",
            ),
        ),
        claims=(
            GroundedClaim(
                claim_id="C000001",
                section="decisions",
                text="A안을 채택하기로 함",
                evidence_ids=("E000001",),
            ),
        ),
        verification=VerificationResult(
            verdicts=(
                ClaimVerdict(
                    claim_id="C000001",
                    verdict="supported",
                    evidence_ids=("E000001",),
                    reason="systemPrompt mentioned auth.json",
                ),
            )
        ),
        private_debug={
            "raw_transcript": "FULL_PRIVATE_TRANSCRIPT",
            "raw_prompt": "systemPrompt",
            "raw_response": "raw response body",
            "auth_path": "C:/Users/soka7/.codex/auth.json",
            "labels": ["do-not-store"],
        },
    )


class SummaryArtifactTests(unittest.TestCase):
    def test_artifact_excludes_sensitive_raw_material(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(
                Path(tempdir),
                "job-1",
                outcome_with_secret_transcript(),
            )

            text = path.read_text(encoding="utf-8")
            self.assertNotIn("FULL_PRIVATE_TRANSCRIPT", text)
            self.assertNotIn("systemPrompt", text)
            self.assertNotIn("raw response body", text)
            self.assertNotIn("raw_prompt", text)
            self.assertNotIn("auth_path", text)
            self.assertNotIn("auth.json", text)
            self.assertNotIn("do-not-store", text)
            self.assertNotIn("internal-only", text)
            self.assertIn("transcript_sha256", text)

    def test_artifact_uses_allowlist_and_quote_hashes_without_exact_text(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(
                Path(tempdir),
                "job-1",
                outcome_with_secret_transcript(),
            )

            artifact = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(artifact),
                {
                    "schema_version",
                    "versions",
                    "transcript_sha256",
                    "quality",
                    "validated_facts",
                    "claims",
                    "verifier_verdicts",
                    "counters",
                    "latencies_ms",
                },
            )
            self.assertEqual(
                set(artifact["validated_facts"][0]),
                {
                    "fact_id",
                    "source_fact_ids",
                    "category",
                    "statement",
                    "evidence_ids",
                    "quote_sha256",
                    "quote_length",
                    "selected_excerpt",
                },
            )
            self.assertEqual(
                artifact["validated_facts"][0]["quote_sha256"],
                sha256("A안을 채택하기로 함".encode("utf-8")).hexdigest(),
            )
            self.assertEqual(
                artifact["validated_facts"][0]["quote_length"],
                len("A안을 채택하기로 함"),
            )
            self.assertIsNone(artifact["validated_facts"][0]["selected_excerpt"])
            self.assertNotIn("A안을 채택하기로 함", json.dumps(artifact["validated_facts"][0], ensure_ascii=False))
            self.assertEqual(
                artifact["claims"],
                [
                    {
                        "claim_id": "C000001",
                        "section": "decisions",
                        "evidence_ids": ["E000001"],
                    }
                ],
            )
            self.assertEqual(
                artifact["verifier_verdicts"],
                [
                    {
                        "claim_id": "C000001",
                        "verdict": "supported",
                        "evidence_ids": ["E000001"],
                    }
                ],
            )
            self.assertEqual(artifact["latencies_ms"], {"total": 12})

    def test_artifact_stores_only_one_fixed_fragment_for_long_quotes(self) -> None:
        outcome = outcome_with_secret_transcript()
        overlong_quote = "긴 선택 구간 " * 200
        overlong_fact = replace(
            outcome.validated_facts[0],
            supporting_quote=overlong_quote,
        )
        outcome = replace(outcome, validated_facts=(overlong_fact,))

        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(Path(tempdir), "job-1", outcome)

            artifact = json.loads(path.read_text(encoding="utf-8"))
            excerpt = artifact["validated_facts"][0]["selected_excerpt"]
            self.assertEqual(set(excerpt), {"fragment", "omitted_count"})
            self.assertLessEqual(len(excerpt["fragment"]), 24)
            self.assertEqual(
                excerpt["omitted_count"],
                len(overlong_quote) - len(excerpt["fragment"]),
            )
            self.assertNotIn(overlong_quote, path.read_text(encoding="utf-8"))

    def test_artifact_quote_fragments_cannot_reconstruct_private_transcript(self) -> None:
        outcome = outcome_with_secret_transcript()
        facts = (
            replace(
                outcome.validated_facts[0],
                fact_id="F000001",
                statement="첫 번째 검증 사실",
                supporting_quote="FULL_",
            ),
            replace(
                outcome.validated_facts[0],
                fact_id="F000002",
                statement="두 번째 검증 사실",
                supporting_quote="PRIVATE_",
            ),
            replace(
                outcome.validated_facts[0],
                fact_id="F000003",
                statement="세 번째 검증 사실",
                supporting_quote="TRANSCRIPT",
            ),
        )
        outcome = replace(outcome, validated_facts=facts)

        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(Path(tempdir), "job-1", outcome)

            text = path.read_text(encoding="utf-8")
            artifact = json.loads(text)
            self.assertNotIn("FULL_PRIVATE_TRANSCRIPT", text)
            self.assertNotIn("FULL_", text)
            self.assertNotIn("PRIVATE_", text)
            self.assertNotIn("TRANSCRIPT", text)
            self.assertTrue(
                all(fact["selected_excerpt"] is None for fact in artifact["validated_facts"])
            )

    def test_artifact_versions_filter_private_keys_and_values(self) -> None:
        outcome = replace(
            outcome_with_secret_transcript(),
            versions={
                "model": "gpt-5.5",
                "schema_version": "summary-quality-v1",
                "engine": "grounded-summary",
                "commit": "abcdef123456",
                "raw_prompt": "systemPrompt",
                "auth_path": "C:/Users/soka7/.codex/auth.json",
                "labels": "internal-only",
                "token": "abc123",
                "secret": "abc123",
                "password": "abc123",
                "api_key": "abc123",
                "bearer": "Bearer abc123",
                "unknown": "safe-looking-but-not-allowed",
                "model2": "x" * 65,
                "path_like_known": "C:/Users/soka7/.codex/auth.json",
            },
        )

        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(Path(tempdir), "job-1", outcome)

            text = path.read_text(encoding="utf-8")
            artifact = json.loads(text)
            self.assertEqual(
                artifact["versions"],
                {
                    "artifact_schema": "summary-evidence-artifact-v1",
                    "summary_quality_schema": "summary-quality-v1",
                    "model": "gpt-5.5",
                    "schema_version": "summary-quality-v1",
                    "engine": "grounded-summary",
                    "commit": "abcdef123456",
                },
            )
            self.assertNotIn("systemPrompt", text)
            self.assertNotIn("auth.json", text)
            self.assertNotIn("internal-only", text)
            self.assertNotIn("abc123", text)
            self.assertNotIn("Bearer", text)
            self.assertNotIn("unknown", text)
            self.assertNotIn("safe-looking-but-not-allowed", text)

    def test_artifact_versions_filter_private_values_on_known_keys(self) -> None:
        base_outcome = outcome_with_secret_transcript()
        outcome = replace(
            base_outcome,
            quality=replace(
                base_outcome.quality,
                schema_version="C:/Users/soka7/.codex/auth.json",
            ),
            versions={
                "model": "Bearer-token",
                "schema_version": "secret",
                "engine": "C:/Users/soka7/.codex/auth.json",
                "commit": "abcdef1",
            },
        )

        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(Path(tempdir), "job-1", outcome)

            text = path.read_text(encoding="utf-8")
            artifact = json.loads(text)
            self.assertEqual(
                artifact["versions"],
                {
                    "artifact_schema": "summary-evidence-artifact-v1",
                    "summary_quality_schema": "summary-quality-v1",
                    "commit": "abcdef1",
                },
            )
            self.assertNotIn("Bearer-token", text)
            self.assertNotIn("secret", text)
            self.assertNotIn("auth.json", text)

    def test_artifact_allows_only_public_latency_stage_keys(self) -> None:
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
        outcome = replace(
            outcome_with_secret_transcript(),
            quality=replace(
                passing_quality(),
                latencies_ms={
                    **allowed_latencies,
                    "access_token": 101,
                    "api_key": 102,
                    "secret": 103,
                    "password": 104,
                    "bearer": 105,
                    "path": 106,
                    "raw_prompt": 107,
                    "custom_stage": 108,
                    "ledger_invalid": -1,
                    "chunking_invalid": 2.5,
                },
            ),
        )

        with tempfile.TemporaryDirectory() as tempdir:
            path = write_evidence_artifact(Path(tempdir), "job-1", outcome)

            text = path.read_text(encoding="utf-8")
            artifact = json.loads(text)
            self.assertEqual(artifact["latencies_ms"], allowed_latencies)
            self.assertEqual(artifact["quality"]["latencies_ms"], allowed_latencies)
            for private_key in (
                "access_token",
                "api_key",
                "secret",
                "password",
                "bearer",
                "raw_prompt",
                "custom_stage",
                "ledger_invalid",
                "chunking_invalid",
            ):
                self.assertNotIn(private_key, text)
            self.assertNotIn('"path"', text)

    def test_job_id_sanitizes_and_write_uses_temp_sibling_replace(self) -> None:
        original_replace = Path.replace
        calls: list[tuple[Path, Path]] = []

        def recording_replace(self: Path, target: Path | str) -> Path:
            target_path = Path(target)
            calls.append((self, target_path))
            return original_replace(self, target_path)

        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir)
            with patch("pathlib.Path.replace", recording_replace):
                path = write_evidence_artifact(
                    directory,
                    "../job 1:한글/auth.json",
                    outcome_with_secret_transcript(),
                )

            self.assertEqual(path.name, "job_1_auth_json.summary-evidence.json")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0].parent, directory)
            self.assertEqual(calls[0][1], path)
            self.assertIn(".tmp", calls[0][0].name)
            self.assertFalse(list(directory.glob("*.tmp")))
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
