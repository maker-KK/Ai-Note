from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import AsyncMock, patch

from services.app_config import AppConfig
from services.loop_seam import LoopEmitResult
from services.pipeline import MeetingPipeline, MeetingProcessRequest
from services.summary_grounding.config import SummaryGroundingConfig
from services.summary_grounding.engine import GroundedSummaryEngine
from services.summary_grounding.models import (
    GroundedSummaryOutcome,
    SummaryContext,
    SummaryQuality,
)


def _quality(gate_passed: bool) -> SummaryQuality:
    return SummaryQuality(
        enabled=True,
        schema_version="summary-quality-v1",
        gate_passed=gate_passed,
        gate_reasons=() if gate_passed else ("support_precision_below_minimum",),
        reference_closure=1.0,
        evidence_coverage=1.0 if gate_passed else 0.5,
        critical_citation_coverage=1.0 if gate_passed else 0.0,
        model_assisted_support_precision=1.0 if gate_passed else 0.5,
        critical_model_assisted_precision=1.0 if gate_passed else 0.0,
        invalid_reference_count=0,
        excluded_fact_count=0,
        unsupported_action_count=0 if gate_passed else 1,
        contradiction_count=0,
        abstention_count=0,
        latencies_ms={"total": 12},
    )


def _summary(*, gate_passed: bool, action: str) -> dict[str, object]:
    quality = _quality(gate_passed)
    return {
        "meeting": {
            "title": "근거 회의록",
            "date": "2026-07-11",
            "participants": ["홍길동"],
            "project": "grounded",
            "one_line_summary": "검증 결과",
            "decisions_text": "검증된 결정",
        },
        "page_body_markdown": "## 검증 결과\n\n- 근거 있음",
        "action_items": (
            [{"task": action, "owner_name": "automation"}]
            if gate_passed
            else []
        ),
        "meta": {
            "recommended_status": "완료" if gate_passed else "재정리필요",
        },
        "summary_quality": quality.as_dict(),
    }


def _outcome(*, gate_passed: bool, action: str = "검증된 보고서 생성") -> GroundedSummaryOutcome:
    quality = _quality(gate_passed)
    return GroundedSummaryOutcome(
        transcript_sha256="a" * 64,
        summary=_summary(gate_passed=gate_passed, action=action),
        quality=quality,
    )


def _canonical_invalid_quality() -> dict[str, object]:
    return SummaryQuality(
        enabled=True,
        schema_version="summary-quality-v1",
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
    ).as_dict()


def _invalid_full_quality_values() -> list[object]:
    passing = _quality(True).as_dict()
    missing = dict(passing)
    missing.pop("reference_closure")
    return [
        {**passing, "extra": "untrusted"},
        missing,
        {**passing, "schema_version": "summary-quality-v0"},
        {**passing, "enabled": 1},
        {**passing, "gate_passed": "true"},
        {**passing, "gate_reasons": ()},
        {**passing, "reference_closure": True},
        {**passing, "evidence_coverage": "1.0"},
        {**passing, "critical_citation_coverage": float("nan")},
        {**passing, "model_assisted_support_precision": float("inf")},
        {**passing, "critical_model_assisted_precision": -0.1},
        {**passing, "invalid_reference_count": True},
        {**passing, "excluded_fact_count": -1},
        {**passing, "latencies_ms": []},
        {**passing, "gate_reasons": ["failure"]},
        {**passing, "contradiction_count": 1},
        {
            **_quality(False).as_dict(),
            "gate_reasons": [],
        },
    ]


class _RaisingAsDict:
    def as_dict(self) -> dict[str, object]:
        raise RuntimeError("RAW_OUTCOME_QUALITY_EXCEPTION")


class _RaisingOutcomeAccess:
    def __init__(self, attribute: str) -> None:
        self._attribute = attribute

    @property
    def quality(self) -> object:
        if self._attribute == "quality":
            raise RuntimeError("RAW_OUTCOME_QUALITY_ACCESS")
        return _quality(True)

    @property
    def summary(self) -> object:
        if self._attribute == "summary":
            raise RuntimeError("RAW_OUTCOME_SUMMARY_ACCESS")
        return _summary(gate_passed=True, action="UNSAFE_OUTCOME_ACTION")


class _SnapshotOnlyMapping(Mapping[str, object]):
    def __init__(self, values: Mapping[str, object]) -> None:
        self.values = dict(values)
        self.items_calls = 0

    def items(self) -> tuple[tuple[str, object], ...]:
        self.items_calls += 1
        if self.items_calls > 1:
            raise RuntimeError("raw_transcript SECRET")
        return tuple(self.values.items())

    def keys(self) -> object:
        raise RuntimeError("raw_transcript SECRET")

    def __getitem__(self, key: str) -> object:
        raise RuntimeError(f"unexpected access: {key} raw_transcript SECRET")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("unexpected iteration raw_transcript SECRET")

    def __len__(self) -> int:
        return len(self.values)


def _transcription() -> dict[str, object]:
    return {
        "text": "검증 가능한 회의 내용",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "검증 가능한 회의 내용"},
        ],
        "duration": 10.0,
        "metrics": {"backend": "test", "model": "test.bin", "rtf": 0.1},
    }


class _Job:
    def __init__(self, job_id: str = "job-grounded") -> None:
        self.job_id = job_id
        self.progress = 0
        self.events: list[dict[str, object]] = []
        self.finished = False

    async def emit(
        self,
        stage: str,
        progress: int,
        message: str = "",
        **payload: object,
    ) -> None:
        self.progress = progress
        self.events.append(
            {"stage": stage, "progress": progress, "message": message, **payload}
        )

    async def finish(self) -> None:
        self.finished = True


class PipelineSummaryGroundingTests(unittest.IsolatedAsyncioTestCase):
    def _pipeline(self, root: Path, *, enabled: bool) -> MeetingPipeline:
        grounding = SummaryGroundingConfig(
            enabled=enabled,
            max_workers=2,
            min_evidence_coverage=0.90,
            min_critical_precision=0.95,
            require_zero_contradictions=True,
            evidence_dir=root / "evidence",
        )
        config = AppConfig(
            upload_dir=root / "uploads",
            static_dir=root / "static",
            max_file_mb=500,
            loop_seam_enabled=True,
            loop_inbox_dir=root / "loop-inbox",
            loop_ledger_path=root / "loop-ledger.jsonl",
            loop_data_class="internal",
            summary_grounding=grounding,
        )
        return MeetingPipeline(config)

    def _request(self, root: Path) -> MeetingProcessRequest:
        audio_path = root / "meeting.wav"
        audio_path.write_bytes(b"RIFF")
        return MeetingProcessRequest(
            audio_path=audio_path,
            meeting_date="2026-07-11",
            participants_csv="홍길동, 김영희",
            project_hint="grounded",
            glossary="용어",
            prior_context="이전 회의",
            meeting_note="사용자 메모",
        )

    @staticmethod
    def _summary_context(request: MeetingProcessRequest) -> SummaryContext:
        return SummaryContext(
            meeting_date=request.meeting_date,
            participants=("홍길동", "김영희"),
            project_hint=request.project_hint,
            prior_context=request.prior_context,
            meeting_notes=request.meeting_note,
        )

    async def test_failed_grounding_writes_review_page_without_tasks_or_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = self._pipeline(root, enabled=True)
            request = self._request(root)
            job = _Job()
            outcome = _outcome(gate_passed=False)
            notion_result = {
                "meeting_page_id": "meeting-1",
                "meeting_url": "https://notion/meeting-1",
                "task_ids": [],
                "warnings": [],
            }

            with (
                patch.object(
                    pipeline,
                    "_transcribe",
                    new=AsyncMock(return_value=_transcription()),
                ),
                patch.object(
                    GroundedSummaryEngine,
                    "summarize",
                    return_value=outcome,
                ) as grounded_call,
                patch("services.pipeline.llm.summarize") as legacy_call,
                patch(
                    "services.pipeline.notion.create_meeting_and_tasks",
                    return_value=notion_result,
                ) as notion_call,
                patch("services.pipeline.loop_seam.emit_action_items") as loop_call,
                patch.dict(
                    os.environ,
                    {"NOTION_MEETINGS_DS_ID": "meetings", "NOTION_TASKS_DS_ID": "tasks"},
                ),
            ):
                await pipeline.run(job, request)

        grounded_call.assert_called_once()
        context = grounded_call.call_args.kwargs["context"]
        self.assertEqual(context.participants, ("홍길동", "김영희"))
        self.assertEqual(context.meeting_notes, "사용자 메모")
        legacy_call.assert_not_called()
        self.assertFalse(notion_call.call_args.kwargs["allow_task_creation"])
        self.assertEqual(
            notion_call.call_args.kwargs["status_override"],
            "재정리필요",
        )
        loop_call.assert_not_called()
        done = next(event for event in job.events if event["stage"] == "done")
        result = done["result"]
        self.assertFalse(result["summary_quality"]["gate_passed"])
        self.assertEqual(result["loop"]["draft_count"], 0)
        self.assertIn("grounding gate", " ".join(result["loop"]["notes"]))
        self.assertTrue(job.finished)

    async def test_passing_grounding_sends_engine_summary_objects_to_both_sinks(self) -> None:
        from tests.test_summary_engine import (
            MixedActionVerdictClient,
            supported_only_outcome,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = self._pipeline(root, enabled=True)
            request = self._request(root)
            job = _Job()
            outcome = supported_only_outcome(
                job_id="pipeline-supported-only",
                summary_context=self._summary_context(request),
            )
            notion_result = {
                "meeting_page_id": "meeting-2",
                "meeting_url": "https://notion/meeting-2",
                "task_ids": ["task-1"],
                "warnings": [],
            }

            with (
                patch.object(
                    pipeline,
                    "_transcribe",
                    new=AsyncMock(return_value=_transcription()),
                ),
                patch.object(GroundedSummaryEngine, "summarize", return_value=outcome),
                patch("services.pipeline.llm.summarize") as legacy_call,
                patch(
                    "services.pipeline.notion.create_meeting_and_tasks",
                    return_value=notion_result,
                ) as notion_call,
                patch(
                    "services.pipeline.loop_seam.emit_action_items",
                    return_value=LoopEmitResult(
                        run_id=job.job_id,
                        enabled=True,
                        data_class="internal",
                    ),
                ) as loop_call,
                patch.dict(
                    os.environ,
                    {"NOTION_MEETINGS_DS_ID": "meetings", "NOTION_TASKS_DS_ID": "tasks"},
                ),
            ):
                await pipeline.run(job, request)

        legacy_call.assert_not_called()
        self.assertEqual(notion_call.call_args.args[2], outcome.summary)
        self.assertIsNot(notion_call.call_args.args[2], outcome.summary)
        self.assertTrue(notion_call.call_args.kwargs["allow_task_creation"])
        self.assertIsNone(notion_call.call_args.kwargs["status_override"])
        self.assertEqual(
            loop_call.call_args.args[0],
            outcome.summary["action_items"],
        )
        self.assertNotIn(
            MixedActionVerdictClient.unsupported_text,
            [item["task"] for item in loop_call.call_args.args[0]],
        )
        done = next(event for event in job.events if event["stage"] == "done")
        self.assertTrue(done["result"]["summary_quality"]["gate_passed"])

    async def test_grounded_pipeline_ignores_tampered_outcome_summary_and_rerenders(self) -> None:
        from tests.test_summary_engine import supported_only_outcome

        tampered_summaries: list[Mapping[str, object]] = [
            {
                "meeting": "RAW_UNSAFE malformed meeting",
                "page_body_markdown": "RAW_UNSAFE page",
                "action_items": [{"task": "RAW_UNSAFE action"}],
                "meta": {"recommended_status": "완료"},
            },
            _summary(gate_passed=True, action="RAW_UNSAFE action") | {
                "page_body_markdown": "## RAW_UNSAFE page",
            },
        ]

        for index, tampered_summary in enumerate(tampered_summaries):
            with self.subTest(index=index):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    pipeline = self._pipeline(root, enabled=True)
                    request = self._request(root)
                    job = _Job(job_id=f"job-tampered-summary-{index}")
                    canonical_outcome = supported_only_outcome(
                        job_id=job.job_id,
                        summary_context=self._summary_context(request),
                    )
                    tampered_outcome = replace(
                        canonical_outcome,
                        summary=tampered_summary,
                    )
                    notion_result = {
                        "meeting_page_id": "meeting-supported",
                        "meeting_url": "https://notion/meeting-supported",
                        "task_ids": ["task-supported"],
                        "warnings": [],
                    }

                    with (
                        patch.object(
                            pipeline,
                            "_transcribe",
                            new=AsyncMock(return_value=_transcription()),
                        ),
                        patch.object(
                            GroundedSummaryEngine,
                            "summarize",
                            return_value=tampered_outcome,
                        ),
                        patch(
                            "services.pipeline.notion.create_meeting_and_tasks",
                            return_value=notion_result,
                        ) as notion_call,
                        patch(
                            "services.pipeline.loop_seam.emit_action_items",
                            return_value=LoopEmitResult(
                                run_id=job.job_id,
                                enabled=True,
                                data_class="internal",
                            ),
                        ) as loop_call,
                        patch.dict(
                            os.environ,
                            {
                                "NOTION_MEETINGS_DS_ID": "meetings",
                                "NOTION_TASKS_DS_ID": "tasks",
                            },
                        ),
                    ):
                        await pipeline.run(job, request)

                self.assertFalse(any(event["stage"] == "error" for event in job.events))
                rendered = notion_call.call_args.args[2]
                self.assertEqual(rendered, canonical_outcome.summary)
                self.assertIsNot(rendered, tampered_summary)
                self.assertEqual(
                    loop_call.call_args.args[0],
                    canonical_outcome.summary["action_items"],
                )
                self.assertNotIn("RAW_UNSAFE", repr(rendered))
                self.assertNotIn("RAW_UNSAFE", repr(loop_call.call_args))
                self.assertNotIn("RAW_UNSAFE", repr(job.events))

    async def test_run_freezes_stateful_quality_mapping_as_plain_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = self._pipeline(root, enabled=True)
            request = self._request(root)
            job = _Job(job_id="job-stateful-quality")
            summary = _summary(gate_passed=True, action="검증된 작업")
            original = _quality(True).as_dict()
            nested = _SnapshotOnlyMapping(original["latencies_ms"])
            outer_values = {**original, "latencies_ms": nested}
            stateful_quality = _SnapshotOnlyMapping(outer_values)
            notion_result = {
                "meeting_page_id": "meeting-stateful",
                "meeting_url": "https://notion/meeting-stateful",
                "task_ids": ["task-stateful"],
                "warnings": [],
            }

            with (
                patch.object(
                    pipeline,
                    "_transcribe",
                    new=AsyncMock(return_value=_transcription()),
                ),
                patch.object(
                    pipeline,
                    "_summarize",
                    new=AsyncMock(return_value=(summary, stateful_quality)),
                ),
                patch(
                    "services.pipeline.notion.create_meeting_and_tasks",
                    return_value=notion_result,
                ) as notion_call,
                patch(
                    "services.pipeline.loop_seam.emit_action_items",
                    return_value=LoopEmitResult(
                        run_id=job.job_id,
                        enabled=True,
                        data_class="internal",
                    ),
                ) as loop_call,
                patch.dict(
                    os.environ,
                    {
                        "NOTION_MEETINGS_DS_ID": "meetings",
                        "NOTION_TASKS_DS_ID": "tasks",
                    },
                ),
            ):
                await pipeline.run(job, request)

        self.assertFalse(any(event["stage"] == "error" for event in job.events))
        self.assertEqual(stateful_quality.items_calls, 1)
        self.assertEqual(nested.items_calls, 1)
        notion_call.assert_called_once()
        loop_call.assert_called_once()
        done = next(event for event in job.events if event["stage"] == "done")
        public_quality = done["result"]["summary_quality"]
        self.assertIs(type(public_quality), dict)
        self.assertIs(type(public_quality["gate_reasons"]), list)
        self.assertIs(type(public_quality["latencies_ms"]), dict)
        self.assertEqual(public_quality["latencies_ms"], {"total": 12})
        self.assertEqual(stateful_quality.values, outer_values)
        self.assertIs(stateful_quality.values["latencies_ms"], nested)
        self.assertNotIn("SECRET", repr(job.events))

    async def test_malformed_grounded_quality_fails_closed_without_job_error(self) -> None:
        malformed_values = _invalid_full_quality_values()

        for index, malformed in enumerate(malformed_values):
            with self.subTest(malformed=malformed):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    pipeline = self._pipeline(root, enabled=True)
                    request = self._request(root)
                    job = _Job(job_id=f"job-malformed-{index}")
                    summary = _summary(
                        gate_passed=True,
                        action="quality 오류 시 생성되면 안 되는 작업",
                    )
                    notion_result = {
                        "meeting_page_id": "meeting-review",
                        "meeting_url": "https://notion/meeting-review",
                        "task_ids": [],
                        "warnings": [],
                    }

                    with (
                        patch.object(
                            pipeline,
                            "_transcribe",
                            new=AsyncMock(return_value=_transcription()),
                        ),
                        patch.object(
                            pipeline,
                            "_summarize",
                            new=AsyncMock(return_value=(summary, malformed)),
                        ),
                        patch(
                            "services.notion.fetch_data_source_schema",
                            return_value={
                                "이름": {"type": "title"},
                                "상태": {"type": "status"},
                            },
                        ) as fetch_schema,
                        patch(
                            "services.notion.create_page",
                            return_value={
                                "id": notion_result["meeting_page_id"],
                                "url": notion_result["meeting_url"],
                            },
                        ) as create_page,
                        patch("services.pipeline.loop_seam.emit_action_items") as loop_call,
                        patch.dict(
                            os.environ,
                            {
                                "NOTION_MEETINGS_DS_ID": "meetings",
                                "NOTION_TASKS_DS_ID": "tasks",
                            },
                        ),
                    ):
                        await pipeline.run(job, request)

                self.assertFalse(
                    any(event["stage"] == "error" for event in job.events)
                )
                fetch_schema.assert_called_once_with("meetings")
                create_page.assert_called_once()
                self.assertEqual(
                    create_page.call_args.args[1]["상태"],
                    {"status": {"name": "재정리필요"}},
                )
                loop_call.assert_not_called()
                done = next(event for event in job.events if event["stage"] == "done")
                self.assertEqual(
                    done["result"]["summary_quality"],
                    _canonical_invalid_quality(),
                )

    async def test_malformed_engine_outcome_is_rebuilt_as_trusted_review_summary(self) -> None:
        from tests.test_summary_engine import supported_only_outcome

        unsafe_summary = _summary(
            gate_passed=True,
            action="UNSAFE_OUTCOME_ACTION",
        )
        typed_outcome = supported_only_outcome(job_id="malformed-typed-outcome")
        unsafe_typed_outcome = replace(typed_outcome, summary=unsafe_summary)
        malformed_outcomes: list[object] = [
            SimpleNamespace(summary=unsafe_summary, quality=None),
            SimpleNamespace(summary=unsafe_summary, quality=object()),
            SimpleNamespace(summary=unsafe_summary, quality=_RaisingAsDict()),
            SimpleNamespace(
                summary=unsafe_summary,
                quality=SimpleNamespace(as_dict=lambda: ["not-a-mapping"]),
            ),
            SimpleNamespace(
                summary=unsafe_summary,
                quality=SimpleNamespace(as_dict=lambda: {"enabled": True}),
            ),
            SimpleNamespace(
                summary=unsafe_summary,
                quality=SimpleNamespace(
                    as_dict=lambda: {
                        **_quality(True).as_dict(),
                        "schema_version": "wrong",
                    }
                ),
            ),
            _RaisingOutcomeAccess("quality"),
            _RaisingOutcomeAccess("summary"),
            SimpleNamespace(summary=["not-a-mapping"], quality=_quality(True)),
            replace(unsafe_typed_outcome, claims=list(typed_outcome.claims)),
            replace(unsafe_typed_outcome, verification=object()),
            replace(
                unsafe_typed_outcome,
                quality=SimpleNamespace(as_dict=lambda: _quality(True).as_dict()),
            ),
            replace(
                unsafe_typed_outcome,
                validated_facts=list(typed_outcome.validated_facts),
            ),
            replace(unsafe_typed_outcome, transcript_sha256=object()),
            replace(
                unsafe_typed_outcome,
                quality=replace(
                    typed_outcome.quality,
                    latencies_ms={"total": 1, "raw_transcript": 2},
                ),
            ),
        ]

        for index, malformed_outcome in enumerate(malformed_outcomes):
            with self.subTest(index=index):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    pipeline = self._pipeline(root, enabled=True)
                    request = self._request(root)
                    job = _Job(job_id=f"job-malformed-outcome-{index}")

                    with (
                        patch.object(
                            pipeline,
                            "_transcribe",
                            new=AsyncMock(return_value=_transcription()),
                        ),
                        patch.object(
                            GroundedSummaryEngine,
                            "summarize",
                            return_value=malformed_outcome,
                        ),
                        patch(
                            "services.notion.fetch_data_source_schema",
                            return_value={
                                "이름": {"type": "title"},
                                "상태": {"type": "status"},
                            },
                        ) as fetch_schema,
                        patch(
                            "services.notion.create_page",
                            return_value={
                                "id": "meeting-review",
                                "url": "https://notion/meeting-review",
                            },
                        ) as create_page,
                        patch("services.pipeline.loop_seam.emit_action_items") as loop_call,
                        patch.dict(
                            os.environ,
                            {
                                "NOTION_MEETINGS_DS_ID": "meetings",
                                "NOTION_TASKS_DS_ID": "tasks",
                            },
                        ),
                    ):
                        await pipeline.run(job, request)

                self.assertFalse(
                    any(event["stage"] == "error" for event in job.events)
                )
                fetch_schema.assert_called_once_with("meetings")
                create_page.assert_called_once()
                properties = create_page.call_args.args[1]
                blocks = create_page.call_args.args[2]
                self.assertEqual(
                    properties["상태"],
                    {"status": {"name": "재정리필요"}},
                )
                self.assertEqual(blocks[0]["type"], "callout")
                self.assertIn("사용자 메모", repr(blocks[0]))
                self.assertIn("자동 검토 필요", repr(blocks))
                self.assertNotIn("UNSAFE_OUTCOME_ACTION", repr(blocks))
                self.assertNotIn("RAW_OUTCOME", repr(blocks))
                self.assertNotIn("RAW_OUTCOME", repr(job.events))
                loop_call.assert_not_called()
                done = next(event for event in job.events if event["stage"] == "done")
                self.assertEqual(
                    done["result"]["summary_quality"],
                    _canonical_invalid_quality(),
                )
                self.assertEqual(done["result"]["task_count"], 0)
                self.assertTrue(job.finished)

    async def test_disabled_grounding_preserves_legacy_calls_and_result_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = self._pipeline(root, enabled=False)
            request = self._request(root)
            job = _Job()
            legacy_summary = {
                "meeting": {"title": "기존 회의록", "date": "2026-07-11"},
                "page_body_markdown": "## 기존 요약",
                "action_items": [{"task": "기존 작업", "owner_name": "automation"}],
                "meta": {"recommended_status": "완료"},
            }
            notion_result = {
                "meeting_page_id": "legacy-meeting",
                "meeting_url": "https://notion/legacy-meeting",
                "task_ids": ["legacy-task"],
                "warnings": [],
            }

            with (
                patch.object(
                    pipeline,
                    "_transcribe",
                    new=AsyncMock(return_value=_transcription()),
                ),
                patch.object(GroundedSummaryEngine, "summarize") as grounded_call,
                patch("services.pipeline.llm.summarize", return_value=legacy_summary) as legacy_call,
                patch(
                    "services.pipeline.notion.create_meeting_and_tasks",
                    return_value=notion_result,
                ) as notion_call,
                patch(
                    "services.pipeline.loop_seam.emit_action_items",
                    return_value=LoopEmitResult(
                        run_id=job.job_id,
                        enabled=True,
                        data_class="internal",
                    ),
                ) as loop_call,
                patch.dict(
                    os.environ,
                    {"NOTION_MEETINGS_DS_ID": "meetings", "NOTION_TASKS_DS_ID": "tasks"},
                ),
            ):
                await pipeline.run(job, request)

        grounded_call.assert_not_called()
        legacy_call.assert_called_once()
        self.assertNotIn("allow_task_creation", notion_call.call_args.kwargs)
        self.assertNotIn("status_override", notion_call.call_args.kwargs)
        self.assertEqual(loop_call.call_args.args[0], legacy_summary["action_items"])
        done = next(event for event in job.events if event["stage"] == "done")
        result = done["result"]
        self.assertEqual(
            {
                "meeting_page_id",
                "meeting_url",
                "task_count",
                "transcript_duration",
                "transcript_len",
                "transcript_preview",
                "transcription",
                "title",
                "warnings",
                "calendar",
                "loop",
            }
            - set(result),
            set(),
        )
        self.assertEqual(
            result["summary_quality"],
            {
                "enabled": False,
                "mode": "legacy",
                "gate_passed": None,
                "gate_reasons": [],
            },
        )


if __name__ == "__main__":
    unittest.main()
