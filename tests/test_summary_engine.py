from __future__ import annotations

import json
import re
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from typing import Any
from unittest.mock import patch

from services import llm
from services.summary_grounding import (
    GroundedSummaryEngine,
    SummaryGroundingConfig,
)
from services.summary_grounding.models import (
    PUBLIC_LATENCY_STAGE_KEYS,
    GroundedSummaryOutcome,
    SummaryContext,
)
from services.summary_grounding import schemas


RAW_SENTINEL = "RAW_EXCEPTION_TRANSCRIPT_PROMPT_RESPONSE"


def config(
    *,
    max_workers: int = 4,
    evidence_dir: Path | None = None,
    min_evidence_coverage: float = 0.90,
    min_critical_precision: float = 0.95,
) -> SummaryGroundingConfig:
    return SummaryGroundingConfig(
        enabled=True,
        max_workers=max_workers,
        min_evidence_coverage=min_evidence_coverage,
        min_critical_precision=min_critical_precision,
        require_zero_contradictions=True,
        evidence_dir=evidence_dir
        or Path(tempfile.gettempdir()) / "whisper_recorder_summary_engine_tests",
    )


def context() -> SummaryContext:
    return SummaryContext(
        meeting_date="2026-07-11",
        participants=("김대리", "박과장"),
        project_hint="회의록자동화",
        prior_context="이전 회의의 사전 맥락",
        meeting_notes="현장 메모",
    )


def segments() -> list[dict[str, Any]]:
    return [
        {"start": 0, "end": 1, "text": "첫 결정은 A안을 채택하기로 했다"},
        {"start": 1, "end": 2, "text": "두 번째 숨김 논의는 예산 검토였다"},
        {"start": 2, "end": 3, "text": "세 번째 숨김 안건은 일정 점검이었다"},
    ]


def long_segments(count: int = 8) -> list[dict[str, Any]]:
    return [
        {
            "start": index,
            "end": index + 1,
            "text": f"{index + 1:02d}번 결정은 A안을 채택하기로 했다 " + ("가" * 5000),
        }
        for index in range(count)
    ]


def action_segments(count: int = 20) -> list[dict[str, Any]]:
    return [
        {
            "start": index,
            "end": index + 1,
            "text": f"검증 작업 {index + 1:02d} 실행",
        }
        for index in range(count)
    ]


def _json_after_marker(text: str, marker: str) -> Any:
    start = text.index(marker) + len(marker)
    decoder = json.JSONDecoder()
    parsed, _ = decoder.raw_decode(text[start:].lstrip())
    return parsed


def _json_between_markers(text: str, marker: str, end_marker: str) -> Any:
    start = text.index(marker) + len(marker)
    end = text.index(end_marker, start)
    return json.loads(text[start:end].strip())


def absent_provenance() -> dict[str, Any]:
    return {
        "source": "absent",
        "derivation": "none",
        "evidence_ids": [],
        "trusted_context_fields": [],
    }


class FakeStructuredClient:
    _STAGE_BY_TITLE = {
        "GroundedFactExtraction": "extraction",
        "GroundedSynthesis": "synthesis",
        "ClaimVerification": "verification",
    }

    _EVIDENCE_LINE = re.compile(r"^(E[0-9]{6}) \[[^\]]+\] (.*)$")

    def __init__(
        self,
        *,
        fail_stage: str | None = None,
        invalid_stage: str | None = None,
        fail_extraction_chunks: set[int] | None = None,
        select_last_evidence: bool = False,
    ) -> None:
        self.fail_stage = fail_stage
        self.invalid_stage = invalid_stage
        self.fail_extraction_chunks = fail_extraction_chunks or set()
        self.select_last_evidence = select_last_evidence
        self.calls: list[dict[str, Any]] = []
        self.schemas_by_stage: dict[str, list[dict[str, Any]]] = {}
        self.extraction_completion_order: list[int] = []
        self.extraction_expected_chunks: list[int] = []
        self._lock = threading.Lock()

    def __call__(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: dict[str, Any],
    ) -> dict[str, Any]:
        stage = self._STAGE_BY_TITLE[output_schema["title"]]
        with self._lock:
            self.calls.append(
                {
                    "stage": stage,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "output_schema": output_schema,
                }
            )
            self.schemas_by_stage.setdefault(stage, []).append(output_schema)

        if stage == "extraction":
            return self._extract(user_prompt)
        if stage == self.fail_stage:
            raise RuntimeError(RAW_SENTINEL)
        if stage == "synthesis":
            return self._synthesize(user_prompt)
        if stage == "verification":
            return self._verify(user_prompt)
        raise AssertionError(stage)

    @property
    def stages(self) -> list[str]:
        return [call["stage"] for call in self.calls]

    def _extract(self, user_prompt: str) -> dict[str, Any]:
        chunk = _json_after_marker(user_prompt, "Untrusted transcript evidence JSON:\n")
        chunk_index = int(chunk["chunk_index"])
        if self.fail_stage == "extraction" or chunk_index in self.fail_extraction_chunks:
            raise RuntimeError(RAW_SENTINEL)

        entries = [
            match.groups()
            for line in str(chunk["chunk_text"]).splitlines()
            if (match := self._EVIDENCE_LINE.match(line))
        ]
        evidence_id, quote = entries[-1 if self.select_last_evidence else 0]
        if self.invalid_stage == "extraction":
            quote = "지원되지 않는 원문"

        with self._lock:
            self.extraction_expected_chunks.append(chunk_index)
            self.extraction_completion_order.append(chunk_index)

        return {
            "schema_version": "grounded-facts-v1",
            "transcript_sha256": chunk["transcript_sha256"],
            "chunk_index": chunk_index,
            "facts": [
                {
                    "fact_id": f"F{chunk_index:06d}",
                    "chunk_index": chunk_index,
                    "fact_index": 1,
                    "category": "decision",
                    "statement": f"{quote} 결정",
                    "evidence_ids": [evidence_id],
                    "supporting_quote": quote,
                    "owner_name": None,
                    "due_date": None,
                    "priority": None,
                    "confidence": 0.99,
                    "owner_provenance": absent_provenance(),
                    "due_date_provenance": absent_provenance(),
                }
            ],
        }

    def _synthesize(self, user_prompt: str) -> dict[str, Any]:
        if self.invalid_stage == "synthesis":
            return {"schema_version": "wrong", "trusted_meeting_metadata": {}}

        trusted_context = _json_between_markers(
            user_prompt,
            "Trusted context:\n",
            "\n\nValidated facts:",
        )
        facts = _json_after_marker(user_prompt, "Validated facts:\n")
        decisions = [
            {
                "claim_id": f"C{index + 2:06d}",
                "text": fact["statement"],
                "evidence_ids": fact["evidence_ids"],
            }
            for index, fact in enumerate(facts)
        ]
        return {
            "schema_version": "grounded-synthesis-v1",
            "trusted_meeting_metadata": {
                "meeting_date": trusted_context["meeting_date"],
                "participants": trusted_context["participants"],
                "project_hint": trusted_context["project_hint"],
                "transcript_sha256": trusted_context["transcript_sha256"],
            },
            "one_line_summary": {
                "claim_id": "C000001",
                "text": facts[0]["statement"],
                "evidence_ids": facts[0]["evidence_ids"],
            },
            "topics": [],
            "decisions": decisions,
            "actions": [],
            "next_agenda": [],
            "abstentions": [],
        }

    def _verify(self, user_prompt: str) -> dict[str, Any]:
        if self.invalid_stage == "verification":
            return {"schema_version": "wrong", "verdicts": []}

        claims = _json_between_markers(
            user_prompt,
            "Claims:\n",
            "\n\nEvidence excerpts:",
        )
        return {
            "schema_version": "claim-verification-v1",
            "verdicts": [
                {
                    "claim_id": claim["claim_id"],
                    "verdict": "supported",
                    "evidence_ids": claim["evidence_ids"],
                    "rationale": "직접 근거",
                }
                for claim in claims
            ],
        }


class MixedActionVerdictClient(FakeStructuredClient):
    unsupported_claim_id = "C000021"
    unsupported_text = "검증 작업 20 실행"

    def _extract(self, user_prompt: str) -> dict[str, Any]:
        chunk = _json_after_marker(user_prompt, "Untrusted transcript evidence JSON:\n")
        chunk_index = int(chunk["chunk_index"])
        entries = [
            match.groups()
            for line in str(chunk["chunk_text"]).splitlines()
            if (match := self._EVIDENCE_LINE.match(line))
        ]
        return {
            "schema_version": "grounded-facts-v1",
            "transcript_sha256": chunk["transcript_sha256"],
            "chunk_index": chunk_index,
            "facts": [
                {
                    "fact_id": f"F{index:06d}",
                    "chunk_index": chunk_index,
                    "fact_index": index,
                    "category": "action",
                    "statement": quote,
                    "evidence_ids": [evidence_id],
                    "supporting_quote": quote,
                    "owner_name": None,
                    "due_date": None,
                    "priority": "중간",
                    "confidence": 0.99,
                    "owner_provenance": absent_provenance(),
                    "due_date_provenance": absent_provenance(),
                }
                for index, (evidence_id, quote) in enumerate(entries, start=1)
            ],
        }

    def _synthesize(self, user_prompt: str) -> dict[str, Any]:
        trusted_context = _json_between_markers(
            user_prompt,
            "Trusted context:\n",
            "\n\nValidated facts:",
        )
        facts = _json_after_marker(user_prompt, "Validated facts:\n")
        return {
            "schema_version": "grounded-synthesis-v1",
            "trusted_meeting_metadata": {
                "meeting_date": trusted_context["meeting_date"],
                "participants": trusted_context["participants"],
                "project_hint": trusted_context["project_hint"],
                "transcript_sha256": trusted_context["transcript_sha256"],
            },
            "one_line_summary": {
                "claim_id": "C000001",
                "text": "검증 작업 실행 계획",
                "evidence_ids": facts[0]["evidence_ids"],
            },
            "topics": [],
            "decisions": [],
            "actions": [
                {
                    "claim_id": f"C{index + 1:06d}",
                    "task": fact["statement"],
                    "owner_name": None,
                    "due_date": None,
                    "priority": "중간",
                    "evidence_ids": fact["evidence_ids"],
                }
                for index, fact in enumerate(facts, start=1)
            ],
            "next_agenda": [],
            "abstentions": [],
        }

    def _verify(self, user_prompt: str) -> dict[str, Any]:
        claims = _json_between_markers(
            user_prompt,
            "Claims:\n",
            "\n\nEvidence excerpts:",
        )
        return {
            "schema_version": "claim-verification-v1",
            "verdicts": [
                {
                    "claim_id": claim["claim_id"],
                    "verdict": (
                        "unsupported"
                        if claim["claim_id"] == self.unsupported_claim_id
                        else "supported"
                    ),
                    "evidence_ids": claim["evidence_ids"],
                    "rationale": "독립 검증 결과",
                }
                for claim in claims
            ],
        }


def supported_only_outcome(
    *,
    job_id: str = "supported-only",
    summary_context: SummaryContext | None = None,
) -> GroundedSummaryOutcome:
    return GroundedSummaryEngine(
        config=config(min_critical_precision=0.95),
        structured_call=MixedActionVerdictClient(),
    ).summarize(
        segments=action_segments(),
        context=summary_context or context(),
        job_id=job_id,
    )


class ClosureBreakingClient(FakeStructuredClient):
    def __init__(self, mode: str) -> None:
        super().__init__(select_last_evidence=True)
        self.mode = mode

    def _extract(self, user_prompt: str) -> dict[str, Any]:
        payload = super()._extract(user_prompt)
        expected_chunk = _json_after_marker(
            user_prompt,
            "Untrusted transcript evidence JSON:\n",
        )["chunk_index"]
        if self.mode == "wrong_top_level_chunk" and expected_chunk == 2:
            payload["chunk_index"] = 1
        if self.mode == "wrong_fact_chunk" and expected_chunk == 2:
            payload["facts"][0]["chunk_index"] = 1
        if self.mode == "outside_chunk_evidence" and expected_chunk == 1:
            payload["facts"][0]["fact_id"] = "F000099"
            payload["facts"][0]["statement"] = "08번 결정은 A안을 채택하기로 했다"
            payload["facts"][0]["evidence_ids"] = ["E000008"]
            payload["facts"][0]["supporting_quote"] = "08번 결정은 A안을 채택하기로 했다"
        if self.mode == "duplicate_chunk_payload" and expected_chunk == 2:
            payload["chunk_index"] = 1
            payload["facts"][0]["fact_id"] = "F000001"
            payload["facts"][0]["chunk_index"] = 1
            payload["facts"][0]["statement"] = "01번 결정은 A안을 채택하기로 했다"
            payload["facts"][0]["evidence_ids"] = ["E000001"]
            payload["facts"][0]["supporting_quote"] = "01번 결정은 A안을 채택하기로 했다"
        return payload


class MalformedStructuredClient(FakeStructuredClient):
    def __init__(self, *, stage: str, payload_kind: str) -> None:
        super().__init__()
        self.stage = stage
        self.payload_kind = payload_kind

    def _malformed_payload(self) -> Any:
        if self.payload_kind == "none":
            return None
        if self.payload_kind == "list":
            return [{"raw_response": RAW_SENTINEL}]
        if self.payload_kind == "bad_chunk_index":
            return {
                "schema_version": "grounded-facts-v1",
                "transcript_sha256": "0" * 64,
                "chunk_index": "bad",
                "facts": [],
            }
        raise AssertionError(self.payload_kind)

    def _extract(self, user_prompt: str) -> Any:
        if self.stage == "extraction":
            return self._malformed_payload()
        return super()._extract(user_prompt)

    def _synthesize(self, user_prompt: str) -> Any:
        if self.stage == "synthesis":
            return self._malformed_payload()
        return super()._synthesize(user_prompt)

    def _verify(self, user_prompt: str) -> Any:
        if self.stage == "verification":
            return self._malformed_payload()
        return super()._verify(user_prompt)


class MissingVerdictClient(FakeStructuredClient):
    def _verify(self, user_prompt: str) -> dict[str, Any]:
        payload = super()._verify(user_prompt)
        payload["verdicts"] = payload["verdicts"][:1]
        return payload


class ValidatorRejectedExtractionClient(FakeStructuredClient):
    def _extract(self, user_prompt: str) -> dict[str, Any]:
        payload = super()._extract(user_prompt)
        chunk = _json_after_marker(user_prompt, "Untrusted transcript evidence JSON:\n")
        if int(chunk["chunk_index"]) == 2:
            payload["schema_version"] = "grounded-facts-v0"
        return payload


class BlockingStructuredClient(FakeStructuredClient):
    def __init__(self, *, release_at: int, **kwargs: Any) -> None:
        super().__init__(select_last_evidence=True, **kwargs)
        self.release_at = release_at
        self.active_extractions = 0
        self.max_active_extractions = 0
        self._condition = threading.Condition()

    def _extract(self, user_prompt: str) -> dict[str, Any]:
        chunk = _json_after_marker(user_prompt, "Untrusted transcript evidence JSON:\n")
        chunk_index = int(chunk["chunk_index"])
        with self._condition:
            self.active_extractions += 1
            self.max_active_extractions = max(
                self.max_active_extractions,
                self.active_extractions,
            )
            if self.max_active_extractions >= self.release_at:
                self._condition.notify_all()
            else:
                self._condition.wait_for(
                    lambda: self.max_active_extractions >= self.release_at,
                    timeout=2,
                )
        try:
            time.sleep(0.03 * (5 - chunk_index))
            return super()._extract(user_prompt)
        finally:
            with self._condition:
                self.active_extractions -= 1
                self._condition.notify_all()


class RecordingExecutor:
    seen_max_workers: list[int] = []

    def __init__(self, max_workers: int) -> None:
        if max_workers <= 0:
            raise AssertionError("ThreadPoolExecutor received zero workers")
        self.seen_max_workers.append(max_workers)

    def __enter__(self) -> "RecordingExecutor":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
        future: Future[Any] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
        return future


class GroundedSummaryEngineTests(unittest.TestCase):
    def test_passing_summary_renders_only_verifier_supported_claims(self) -> None:
        outcome = supported_only_outcome()

        self.assertTrue(outcome.quality.gate_passed)
        self.assertEqual(outcome.quality.critical_model_assisted_precision, 0.95)
        self.assertEqual(outcome.quality.unsupported_action_count, 1)
        self.assertEqual(len(outcome.claims), 21)
        self.assertEqual(len(outcome.verification.verdicts), 21)
        self.assertEqual(len(outcome.verification.supported_claim_ids), 20)
        self.assertEqual(
            outcome.verification.unsupported_claim_ids,
            (MixedActionVerdictClient.unsupported_claim_id,),
        )
        self.assertEqual(len(outcome.summary["action_items"]), 19)
        self.assertNotIn(
            MixedActionVerdictClient.unsupported_text,
            [item["task"] for item in outcome.summary["action_items"]],
        )
        self.assertNotIn(
            MixedActionVerdictClient.unsupported_text,
            outcome.summary["page_body_markdown"],
        )

    def test_constructor_accepts_positional_and_keyword_contracts(self) -> None:
        positional_client = FakeStructuredClient()
        keyword_client = FakeStructuredClient()

        positional = GroundedSummaryEngine(config(), positional_client)
        keyword = GroundedSummaryEngine(
            config=config(),
            structured_call=keyword_client,
        )

        positional_outcome = positional.summarize(
            segments=segments(),
            context=context(),
            job_id="constructor-positional",
        )
        keyword_outcome = keyword.summarize(
            segments=segments(),
            context=context(),
            job_id="constructor-keyword",
        )

        self.assertTrue(positional_outcome.quality.gate_passed)
        self.assertTrue(keyword_outcome.quality.gate_passed)
        self.assertEqual(positional_client.stages, ["extraction", "synthesis", "verification"])
        self.assertEqual(keyword_client.stages, ["extraction", "synthesis", "verification"])

    def test_extractions_run_in_parallel_with_worker_bound_and_sorted_output(self) -> None:
        client = BlockingStructuredClient(release_at=2)
        engine = GroundedSummaryEngine(config=config(max_workers=2), structured_call=client)

        outcome = engine.summarize(
            segments=long_segments(),
            context=context(),
            job_id="parallel",
        )

        self.assertGreaterEqual(client.max_active_extractions, 2)
        self.assertLessEqual(client.max_active_extractions, 2)
        self.assertNotEqual(client.extraction_completion_order, sorted(client.extraction_completion_order))
        self.assertEqual(outcome.validated_fact_ids, tuple(sorted(outcome.validated_fact_ids)))
        self.assertTrue(outcome.quality.gate_passed)

    def test_structured_calls_use_keyword_signature_and_exact_strict_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            client = FakeStructuredClient()
            engine = GroundedSummaryEngine(
                config=config(evidence_dir=Path(tempdir)),
                structured_call=client,
            )

            outcome = engine.summarize(
                segments=segments(),
                context=context(),
                job_id="schemas",
            )

        self.assertTrue(outcome.quality.gate_passed)
        self.assertEqual(client.stages, ["extraction", "synthesis", "verification"])
        self.assertIs(client.schemas_by_stage["extraction"][0], schemas.FACT_EXTRACTION_SCHEMA)
        self.assertIs(client.schemas_by_stage["synthesis"][0], schemas.GROUNDED_SYNTHESIS_SCHEMA)
        self.assertIs(client.schemas_by_stage["verification"][0], schemas.CLAIM_VERIFICATION_SCHEMA)
        self.assertTrue(
            set(outcome.quality.latencies_ms).issubset(PUBLIC_LATENCY_STAGE_KEYS)
        )

    def test_partial_extraction_failure_validates_subset_but_forces_review(self) -> None:
        client = FakeStructuredClient(
            fail_extraction_chunks={1},
            select_last_evidence=True,
        )
        engine = GroundedSummaryEngine(config=config(max_workers=2), structured_call=client)

        outcome = engine.summarize(
            segments=long_segments(),
            context=context(),
            job_id="partial",
        )

        self.assertIn("synthesis", client.stages)
        self.assertIn("verification", client.stages)
        self.assertGreater(len(outcome.validated_facts), 0)
        self.assertFalse(outcome.quality.gate_passed)
        self.assertEqual(outcome.quality.gate_reasons, ("partial_extraction_failed",))
        self.assertEqual(outcome.summary["meta"]["recommended_status"], "재정리필요")
        self.assertEqual(outcome.summary["action_items"], [])

    def test_validator_rejected_payload_forces_partial_review_with_public_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            client = ValidatorRejectedExtractionClient(select_last_evidence=True)
            outcome = GroundedSummaryEngine(
                config=config(max_workers=4, evidence_dir=Path(tempdir)),
                structured_call=client,
            ).summarize(
                segments=long_segments(),
                context=context(),
                job_id="validator-rejected-payload",
            )

            artifact_path = Path(tempdir) / "validator-rejected-payload.summary-evidence.json"
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))

        self.assertEqual(sorted(client.extraction_expected_chunks), [1, 2, 3, 4])
        self.assertGreater(len(outcome.validated_facts), 0)
        self.assertFalse(outcome.quality.gate_passed)
        self.assertEqual(outcome.quality.gate_reasons, ("partial_extraction_failed",))
        self.assertEqual(outcome.summary["meta"]["recommended_status"], "재정리필요")
        self.assertEqual(outcome.summary["action_items"], [])
        self.assertEqual(outcome.quality.excluded_fact_count, 1)
        self.assertEqual(outcome.summary["summary_quality"]["excluded_fact_count"], 1)
        self.assertEqual(artifact["quality"]["excluded_fact_count"], 1)
        self.assertEqual(artifact["counters"]["excluded_fact_count"], 1)

    def test_extraction_payloads_must_close_over_expected_chunk_once(self) -> None:
        for mode in (
            "wrong_top_level_chunk",
            "wrong_fact_chunk",
            "outside_chunk_evidence",
            "duplicate_chunk_payload",
        ):
            with self.subTest(mode=mode):
                client = ClosureBreakingClient(mode)

                outcome = GroundedSummaryEngine(
                    config=config(max_workers=4),
                    structured_call=client,
                ).summarize(
                    segments=long_segments(),
                    context=context(),
                    job_id=mode,
                )

                self.assertEqual(sorted(client.extraction_expected_chunks), [1, 2, 3, 4])
                self.assertFalse(outcome.quality.gate_passed)
                self.assertEqual(outcome.quality.gate_reasons, ("partial_extraction_failed",))
                self.assertEqual(outcome.summary["meta"]["recommended_status"], "재정리필요")

    def test_malformed_stage_payloads_fail_closed_without_raw_material(self) -> None:
        cases = [
            ("extraction", "none", "extraction_failed"),
            ("extraction", "list", "extraction_failed"),
            ("extraction", "bad_chunk_index", "extraction_failed"),
            ("synthesis", "list", "invalid_synthesis"),
            ("verification", "list", "verifier_failed"),
        ]

        for stage, payload_kind, reason in cases:
            with self.subTest(stage=stage, payload_kind=payload_kind):
                outcome = GroundedSummaryEngine(
                    config=config(),
                    structured_call=MalformedStructuredClient(
                        stage=stage,
                        payload_kind=payload_kind,
                    ),
                ).summarize(
                    segments=segments(),
                    context=context(),
                    job_id=f"{stage}-{payload_kind}",
                )

                self.assertFalse(outcome.quality.gate_passed)
                self.assertEqual(outcome.quality.gate_reasons, (reason,))
                self.assertNotIn(RAW_SENTINEL, repr(outcome.summary))
                self.assertNotIn(RAW_SENTINEL, repr(outcome.quality.as_dict()))

    def test_validator_exceptions_fail_closed_without_escaping_raw_text(self) -> None:
        cases = [
            ("validate_extracted_facts", "no_validated_facts"),
            ("validate_synthesis", "invalid_synthesis"),
            ("apply_verdicts", "verifier_failed"),
        ]

        for function_name, reason in cases:
            with self.subTest(function_name=function_name):
                with patch(
                    f"services.summary_grounding.engine.{function_name}",
                    side_effect=RuntimeError(RAW_SENTINEL),
                ):
                    outcome = GroundedSummaryEngine(
                        config=config(),
                        structured_call=FakeStructuredClient(),
                    ).summarize(
                        segments=segments(),
                        context=context(),
                        job_id=function_name,
                    )

                self.assertFalse(outcome.quality.gate_passed)
                self.assertEqual(outcome.quality.gate_reasons, (reason,))
                self.assertNotIn(RAW_SENTINEL, repr(outcome.summary))
                self.assertNotIn(RAW_SENTINEL, repr(outcome.quality.as_dict()))

    def test_missing_verifier_claims_fail_closed_to_verification_gate(self) -> None:
        outcome = GroundedSummaryEngine(
            config=config(),
            structured_call=MissingVerdictClient(),
        ).summarize(
            segments=segments(),
            context=context(),
            job_id="missing-verdict",
        )

        self.assertFalse(outcome.quality.gate_passed)
        self.assertEqual(outcome.quality.gate_reasons, ("verification_fail_closed",))
        self.assertTrue(outcome.verification.fail_closed)
        self.assertEqual(
            outcome.verification.abstained_claim_ids,
            tuple(claim.claim_id for claim in outcome.claims),
        )

    def test_fail_closed_abstention_count_matches_quality_and_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            outcome = GroundedSummaryEngine(
                config=config(evidence_dir=Path(tempdir)),
                structured_call=MissingVerdictClient(),
            ).summarize(
                segments=segments(),
                context=context(),
                job_id="missing-verdict-counters",
            )

            artifact_path = (
                Path(tempdir)
                / "missing-verdict-counters.summary-evidence.json"
            )
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))

        abstention_count = len(outcome.verification.abstained_claim_ids)
        self.assertTrue(outcome.verification.fail_closed)
        self.assertEqual(outcome.quality.gate_reasons, ("verification_fail_closed",))
        self.assertEqual(outcome.summary["meta"]["recommended_status"], "재정리필요")
        self.assertEqual(outcome.summary["action_items"], [])
        self.assertEqual(outcome.quality.abstention_count, abstention_count)
        self.assertEqual(outcome.summary["summary_quality"]["abstention_count"], abstention_count)
        self.assertEqual(artifact["quality"]["abstention_count"], abstention_count)
        self.assertEqual(artifact["counters"]["abstention_count"], abstention_count)

    def test_fixed_failure_reasons_are_review_only(self) -> None:
        cases = [
            ("empty", FakeStructuredClient(), [{"start": 0, "end": 1, "text": " "}], "empty_evidence_ledger"),
            ("all_extraction", FakeStructuredClient(fail_stage="extraction"), segments(), "extraction_failed"),
            ("no_validated_facts", FakeStructuredClient(invalid_stage="extraction"), segments(), "no_validated_facts"),
            ("synthesis", FakeStructuredClient(fail_stage="synthesis"), segments(), "synthesis_failed"),
            ("invalid_synthesis", FakeStructuredClient(invalid_stage="synthesis"), segments(), "invalid_synthesis"),
            ("verifier", FakeStructuredClient(invalid_stage="verification"), segments(), "verifier_failed"),
        ]

        for name, client, input_segments, reason in cases:
            with self.subTest(name=name):
                outcome = GroundedSummaryEngine(
                    config=config(),
                    structured_call=client,
                ).summarize(
                    segments=input_segments,
                    context=context(),
                    job_id=name,
                )

                self.assertFalse(outcome.quality.gate_passed)
                self.assertEqual(outcome.quality.gate_reasons, (reason,))
                self.assertEqual(outcome.summary["meta"]["recommended_status"], "재정리필요")
                self.assertEqual(outcome.summary["action_items"], [])

    def test_one_chunk_path_uses_positive_executor_worker_count(self) -> None:
        RecordingExecutor.seen_max_workers = []
        client = FakeStructuredClient()

        with patch(
            "services.summary_grounding.engine.ThreadPoolExecutor",
            RecordingExecutor,
        ):
            outcome = GroundedSummaryEngine(
                config=config(max_workers=4),
                structured_call=client,
            ).summarize(
                segments=[segments()[0]],
                context=context(),
                job_id="one-chunk",
            )

        self.assertTrue(outcome.quality.gate_passed)
        self.assertEqual(RecordingExecutor.seen_max_workers, [1])

    def test_verifier_receives_only_claim_selected_evidence_excerpts(self) -> None:
        client = FakeStructuredClient()

        GroundedSummaryEngine(
            config=config(),
            structured_call=client,
        ).summarize(
            segments=segments(),
            context=context(),
            job_id="selected-evidence",
        )

        verifier_prompt = [
            call["user_prompt"] for call in client.calls if call["stage"] == "verification"
        ][0]
        self.assertIn("첫 결정은 A안을 채택하기로 했다", verifier_prompt)
        self.assertNotIn("두 번째 숨김 논의", verifier_prompt)
        self.assertNotIn("세 번째 숨김 안건", verifier_prompt)

    def test_artifact_failure_adds_warning_without_changing_summary_gate(self) -> None:
        client = FakeStructuredClient()

        with patch(
            "services.summary_grounding.engine.write_evidence_artifact",
            side_effect=RuntimeError(RAW_SENTINEL),
        ):
            outcome = GroundedSummaryEngine(
                config=config(),
                structured_call=client,
            ).summarize(
                segments=segments(),
                context=context(),
                job_id="artifact-fail",
            )

        self.assertTrue(outcome.quality.gate_passed)
        self.assertEqual(outcome.quality.gate_reasons, ())
        self.assertEqual(outcome.warnings, ("artifact_write_failed",))
        self.assertNotIn(RAW_SENTINEL, repr(outcome.warnings))

    def test_no_legacy_fallback_and_no_raw_exception_material_in_public_outcome(self) -> None:
        client = FakeStructuredClient(fail_stage="synthesis")
        private_segments = [
            {"start": 0, "end": 1, "text": "FULL_PRIVATE_TRANSCRIPT"},
        ]

        with patch.object(
            llm,
            "summarize",
            side_effect=AssertionError("legacy fallback called"),
        ):
            outcome = GroundedSummaryEngine(
                config=config(),
                structured_call=client,
            ).summarize(
                segments=private_segments,
                context=context(),
                job_id="privacy",
            )

        public_material = repr(
            {
                "summary": outcome.summary,
                "quality": outcome.quality.as_dict(),
                "warnings": outcome.warnings,
                "private_debug": outcome.private_debug,
            }
        )
        self.assertNotIn(RAW_SENTINEL, public_material)
        self.assertNotIn("FULL_PRIVATE_TRANSCRIPT", public_material)
        self.assertNotIn("raw_prompt", public_material)
        self.assertNotIn("raw_response", public_material)


if __name__ == "__main__":
    unittest.main()
