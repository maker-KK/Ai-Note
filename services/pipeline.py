"""Meeting processing pipeline orchestration."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from services import google_calendar, llm, loop_seam, notion, whisper
from services.app_config import AppConfig
from services.jobs import JobState
from services.loop_seam import LoopEmitResult
from services.summary_grounding import GroundedSummaryEngine
from services.summary_grounding.models import (
    ClaimVerdict,
    GroundedClaim,
    GroundedSummaryOutcome,
    SummaryContext,
    SummaryQuality,
    ValidatedFact,
    VerificationResult,
)
from services.summary_grounding.quality import (
    canonical_invalid_summary_quality,
    normalize_public_summary_quality,
    normalize_summary_quality,
)
from services.summary_grounding.renderer import (
    render_grounded_summary,
    render_review_summary,
)


logger = logging.getLogger("whisper-recorder.pipeline")


_LEGACY_SUMMARY_QUALITY = {
    "enabled": False,
    "mode": "legacy",
    "gate_passed": None,
    "gate_reasons": [],
}


@dataclass(frozen=True)
class _SummaryGateDecision:
    grounded_enabled: bool
    allow_task_and_loop_creation: bool
    public_quality: dict[str, Any]
    quality_valid: bool


_CLAIM_SECTIONS = frozenset(
    {
        "one_line_summary",
        "topics",
        "decisions",
        "actions",
        "next_agenda",
        "abstentions",
    }
)
_VERDICTS = frozenset({"supported", "unsupported", "contradicted", "abstain"})
_FACT_CATEGORIES = frozenset(
    {"context", "discussion", "decision", "action", "next_agenda"}
)


def _is_optional_str(value: object) -> bool:
    return value is None or type(value) is str


def _is_str_tuple(value: object) -> bool:
    return type(value) is tuple and all(type(item) is str for item in value)


def _valid_grounded_claims(value: object) -> bool:
    if type(value) is not tuple:
        return False
    claim_ids: set[str] = set()
    for claim in value:
        if type(claim) is not GroundedClaim:
            return False
        if (
            type(claim.claim_id) is not str
            or claim.claim_id in claim_ids
            or claim.section not in _CLAIM_SECTIONS
            or type(claim.text) is not str
            or not _is_str_tuple(claim.evidence_ids)
            or not _is_optional_str(claim.owner_name)
            or not _is_optional_str(claim.due_date)
            or not _is_optional_str(claim.priority)
        ):
            return False
        claim_ids.add(claim.claim_id)
    return True


def _valid_verification(
    value: object,
    claims: tuple[GroundedClaim, ...],
    quality: SummaryQuality,
) -> bool:
    if type(value) is not VerificationResult or type(value.verdicts) is not tuple:
        return False
    if (
        type(value.fail_closed) is not bool
        or type(value.critical_failure_count) is not int
        or value.critical_failure_count < 0
        or not _is_str_tuple(value.reasons)
        or (quality.gate_passed and value.fail_closed)
    ):
        return False

    verdict_ids: set[str] = set()
    contradiction_count = 0
    abstention_count = 0
    for verdict in value.verdicts:
        if type(verdict) is not ClaimVerdict:
            return False
        if (
            type(verdict.claim_id) is not str
            or verdict.claim_id in verdict_ids
            or verdict.verdict not in _VERDICTS
            or not _is_str_tuple(verdict.evidence_ids)
            or type(verdict.reason) is not str
        ):
            return False
        verdict_ids.add(verdict.claim_id)
        contradiction_count += verdict.verdict == "contradicted"
        abstention_count += verdict.verdict == "abstain"

    claim_ids = {claim.claim_id for claim in claims}
    if not verdict_ids.issubset(claim_ids):
        return False
    if quality.gate_passed and verdict_ids != claim_ids:
        return False
    return (
        quality.contradiction_count == contradiction_count
        and quality.abstention_count == abstention_count
    )


def _valid_facts(value: object) -> bool:
    if type(value) is not tuple:
        return False
    for fact in value:
        if type(fact) is not ValidatedFact:
            return False
        if (
            type(fact.fact_id) is not str
            or not _is_str_tuple(fact.source_fact_ids)
            or fact.category not in _FACT_CATEGORIES
            or type(fact.statement) is not str
            or not _is_str_tuple(fact.evidence_ids)
            or type(fact.supporting_quote) is not str
            or not _is_optional_str(fact.owner_name)
            or not _is_optional_str(fact.due_date)
            or not _is_optional_str(fact.priority)
            or (
                fact.owner_provenance is not None
                and type(fact.owner_provenance) is not dict
            )
            or (
                fact.due_date_provenance is not None
                and type(fact.due_date_provenance) is not dict
            )
        ):
            return False
    return True


@dataclass(frozen=True)
class MeetingProcessRequest:
    audio_path: Path
    meeting_date: str
    participants_csv: str
    project_hint: str
    glossary: str
    prior_context: str
    audio_profile: str = "upload"
    transcription_profile: str = "balanced"
    enhance_audio: bool = False
    meeting_note: str = ""
    page_id: str | None = None
    calendar_id: str | None = None
    calendar_event_id: str | None = None


class MeetingPipeline:
    def __init__(
        self,
        config: AppConfig,
        transcription_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._config = config
        max_concurrency = (
            config.transcription.max_concurrency
            if config.transcription is not None
            else int(os.environ.get("TRANSCRIPTION_MAX_CONCURRENCY", "1"))
        )
        self._transcription_semaphore = (
            transcription_semaphore
            if transcription_semaphore is not None
            else asyncio.Semaphore(max(1, max_concurrency))
        )

    def _summary_gate_decision(
        self,
        summary_quality: object,
    ) -> _SummaryGateDecision:
        grounding_config = self._config.summary_grounding
        grounded_enabled = (
            grounding_config is not None and grounding_config.enabled is True
        )
        if not grounded_enabled:
            public_quality = (
                dict(summary_quality)
                if isinstance(summary_quality, Mapping)
                else dict(_LEGACY_SUMMARY_QUALITY)
            )
            return _SummaryGateDecision(
                grounded_enabled=False,
                allow_task_and_loop_creation=True,
                public_quality=public_quality,
                quality_valid=True,
            )

        normalized = normalize_public_summary_quality(summary_quality)
        if normalized is not None:
            return _SummaryGateDecision(
                grounded_enabled=True,
                allow_task_and_loop_creation=normalized["gate_passed"] is True,
                public_quality=normalized,
                quality_valid=True,
            )

        return _SummaryGateDecision(
            grounded_enabled=True,
            allow_task_and_loop_creation=False,
            public_quality=canonical_invalid_summary_quality().as_dict(),
            quality_valid=False,
        )

    @staticmethod
    def _summary_context(request: MeetingProcessRequest) -> SummaryContext:
        return SummaryContext(
            meeting_date=request.meeting_date,
            participants=tuple(
                name.strip()
                for name in request.participants_csv.split(",")
                if name.strip()
            ),
            project_hint=request.project_hint or None,
            prior_context=request.prior_context,
            meeting_notes=request.meeting_note,
        )

    @staticmethod
    def _invalid_grounded_summary(
        context: SummaryContext,
    ) -> tuple[Mapping[str, Any], dict[str, Any]]:
        quality = canonical_invalid_summary_quality()
        return render_review_summary(context, quality), quality.as_dict()

    @classmethod
    def _render_grounded_outcome(
        cls,
        context: SummaryContext,
        outcome: object,
    ) -> tuple[Mapping[str, Any], dict[str, Any]]:
        try:
            if type(outcome) is not GroundedSummaryOutcome:
                return cls._invalid_grounded_summary(context)
            quality = normalize_summary_quality(outcome.quality)
            if quality is None or type(outcome.transcript_sha256) is not str:
                return cls._invalid_grounded_summary(context)

            claims = outcome.claims
            validated_facts = outcome.validated_facts
            verification = outcome.verification
            if (
                not _valid_grounded_claims(claims)
                or not _valid_facts(validated_facts)
                or not _valid_verification(verification, claims, quality)
            ):
                return cls._invalid_grounded_summary(context)

            summary = render_grounded_summary(
                context=context,
                transcript_sha256=outcome.transcript_sha256,
                quality=quality,
                claims=claims,
                verification=verification,
                validated_facts=validated_facts,
            )
            public_quality = normalize_public_summary_quality(quality.as_dict())
            if public_quality is None:
                return cls._invalid_grounded_summary(context)
            return summary, public_quality
        except Exception:
            return cls._invalid_grounded_summary(context)

    async def run(self, job: JobState, request: MeetingProcessRequest) -> None:
        loop = asyncio.get_event_loop()
        try:
            tx = await self._transcribe(loop, job, request)
            transcript_text = tx.get("text") or ""
            chars_per_sec = len(transcript_text) / tx["duration"] if tx["duration"] > 0 else 0
            if not transcript_text.strip():
                raise RuntimeError("전사 결과가 비어있습니다.")

            summary, summary_quality = await self._summarize(
                loop,
                job,
                request,
                tx,
                transcript_text,
                chars_per_sec,
            )
            gate = self._summary_gate_decision(summary_quality)
            summary_quality = gate.public_quality
            if gate.grounded_enabled and not gate.quality_valid:
                summary, _ = self._invalid_grounded_summary(
                    self._summary_context(request)
                )
            notion_out = await self._write_notion(
                loop,
                job,
                request,
                summary,
                summary_quality,
                gate_decision=gate,
            )
            loop_out = await self._emit_loop_workorders(
                loop,
                job,
                request,
                summary,
                notion_out,
                summary_quality,
                gate_decision=gate,
            )
            result = await self._build_result(
                loop,
                job,
                request,
                tx,
                transcript_text,
                chars_per_sec,
                summary,
                notion_out,
                loop_out,
                summary_quality,
                gate_decision=gate,
            )
            await job.emit("done", 100, "완료", result=result)
        except Exception as e:
            logger.exception("job %s failed", job.job_id)
            await job.emit("error", job.progress, f"실패: {e}", error=str(e))
        finally:
            await job.finish()
            self._archive_or_cleanup(job, request.audio_path)

    async def _transcribe(
        self,
        loop: asyncio.AbstractEventLoop,
        job: JobState,
        request: MeetingProcessRequest,
    ) -> dict[str, Any]:
        await job.emit("transcribing", 5, "전사 시작")
        started_at = time.time()
        async with self._transcription_semaphore:
            tx = await loop.run_in_executor(
                None,
                lambda: whisper.transcribe(
                    request.audio_path,
                    language=os.environ.get("WHISPER_LANG", "ko"),
                    initial_prompt=request.glossary,
                    audio_profile=request.audio_profile,
                    transcription_profile=request.transcription_profile,
                    enhance_audio=request.enhance_audio,
                ),
            )
        elapsed = time.time() - started_at
        transcript_text = tx.get("text") or ""
        chars_per_sec = len(transcript_text) / tx["duration"] if tx["duration"] > 0 else 0
        metrics = tx.get("metrics") or {}
        logger.info(
            "transcribed %.1fs audio in %.1fs - backend=%s model=%s threads=%s "
            "preprocess=%.2fs inference=%.2fs rtf=%.4f text_len=%d chars_per_sec=%.1f segments=%d",
            tx["duration"],
            elapsed,
            metrics.get("backend", "unknown"),
            metrics.get("model", "unknown"),
            metrics.get("threads", "unknown"),
            float(metrics.get("preprocess_sec") or 0.0),
            float(metrics.get("inference_sec") or 0.0),
            float(metrics.get("rtf") or 0.0),
            len(transcript_text),
            chars_per_sec,
            len(tx.get("segments", [])),
        )
        if tx["duration"] > 60 and chars_per_sec < 1.5:
            logger.warning(
                "SPARSE TRANSCRIPT: %.1f chars/sec (expected >=3). text_len=%d duration=%.0fs",
                chars_per_sec,
                len(transcript_text),
                tx["duration"],
            )
        await job.emit("transcribing", 30, f"전사 완료 ({tx['duration']:.0f}s 오디오, {len(transcript_text)}자)")
        return tx

    async def _summarize(
        self,
        loop: asyncio.AbstractEventLoop,
        job: JobState,
        request: MeetingProcessRequest,
        tx: dict[str, Any],
        transcript_text: str,
        chars_per_sec: float,
    ) -> tuple[Mapping[str, Any], dict[str, Any]]:
        await job.emit("summarizing", 40, "LLM 요약 시작")
        grounding_config = self._config.summary_grounding
        if grounding_config is not None and grounding_config.enabled:
            context = self._summary_context(request)
            outcome = await loop.run_in_executor(
                None,
                lambda: GroundedSummaryEngine(
                    grounding_config,
                    llm.generate_structured,
                ).summarize(
                    segments=tx.get("segments") or [],
                    context=context,
                    job_id=job.job_id,
                ),
            )
            await job.emit("summarizing", 65, "근거 검증 요약 완료")
            return self._render_grounded_outcome(context, outcome)

        llm_transcript = transcript_text
        if tx["duration"] > 60 and chars_per_sec < 1.5:
            llm_transcript = (
                f"[전사 품질 경고: {tx['duration']:.0f}초 오디오에서 {len(transcript_text)}자만 인식됨 "
                f"({chars_per_sec:.1f}자/초). 음성 인식 실패 구간이 많을 수 있음.]\n\n"
                + transcript_text
            )

        summary = await loop.run_in_executor(
            None,
            lambda: llm.summarize(
                transcript=llm_transcript,
                meeting_date=request.meeting_date,
                participants_csv=request.participants_csv,
                project_hint=request.project_hint,
                glossary=request.glossary,
                prior_context=request.prior_context,
            ),
        )
        await job.emit("summarizing", 65, "요약 완료")
        return summary, dict(_LEGACY_SUMMARY_QUALITY)

    async def _write_notion(
        self,
        loop: asyncio.AbstractEventLoop,
        job: JobState,
        request: MeetingProcessRequest,
        summary: Mapping[str, Any],
        summary_quality: object,
        *,
        gate_decision: _SummaryGateDecision | None = None,
    ) -> dict[str, Any]:
        await job.emit("writing_notion", 75, "Notion 페이지 생성")
        gate = gate_decision or self._summary_gate_decision(summary_quality)
        if gate.grounded_enabled:
            out = await loop.run_in_executor(
                None,
                lambda: notion.create_meeting_and_tasks(
                    os.environ["NOTION_MEETINGS_DS_ID"],
                    os.environ["NOTION_TASKS_DS_ID"],
                    summary,
                    existing_page_id=request.page_id,
                    meeting_note=request.meeting_note,
                    allow_task_creation=gate.allow_task_and_loop_creation,
                    status_override=(
                        None
                        if gate.allow_task_and_loop_creation
                        else "재정리필요"
                    ),
                ),
            )
        else:
            out = await loop.run_in_executor(
                None,
                lambda: notion.create_meeting_and_tasks(
                    os.environ["NOTION_MEETINGS_DS_ID"],
                    os.environ["NOTION_TASKS_DS_ID"],
                    summary,
                    existing_page_id=request.page_id,
                    meeting_note=request.meeting_note,
                ),
            )
        await job.emit("creating_tasks", 92, f"Action Items {len(out['task_ids'])}건 생성")
        return out

    async def _emit_loop_workorders(
        self,
        loop: asyncio.AbstractEventLoop,
        job: JobState,
        request: MeetingProcessRequest,
        summary: Mapping[str, Any],
        notion_out: dict[str, Any],
        summary_quality: object,
        *,
        gate_decision: _SummaryGateDecision | None = None,
    ) -> LoopEmitResult:
        await job.emit("preparing_loop", 94, "검증형 루프 초안 준비")
        gate = gate_decision or self._summary_gate_decision(summary_quality)
        if gate.grounded_enabled and not gate.allow_task_and_loop_creation:
            return LoopEmitResult(
                run_id=job.job_id,
                enabled=self._config.loop_seam_enabled,
                data_class=self._config.loop_data_class,
                notes=("summary grounding gate failed; no Work Orders written.",),
            )

        meeting = summary.get("meeting") or {}
        meeting_ctx = {
            "title": meeting.get("title"),
            "date": meeting.get("date") or request.meeting_date,
            "participants": meeting.get("participants") or [],
            "project": meeting.get("project") or request.project_hint,
            "meeting_url": notion_out.get("meeting_url"),
            "data_class": self._config.loop_data_class,
        }
        try:
            result = await loop.run_in_executor(
                None,
                lambda: loop_seam.emit_action_items(
                    summary.get("action_items", []) or [],
                    meeting_ctx=meeting_ctx,
                    meta=summary.get("meta") or {},
                    enabled=self._config.loop_seam_enabled,
                    inbox_dir=self._config.loop_inbox_dir or Path(".loop/inbox"),
                    ledger_path=self._config.loop_ledger_path,
                    run_id=job.job_id,
                ),
            )
        except Exception as e:
            logger.exception("loop seam failed for job=%s", job.job_id)
            return LoopEmitResult(
                run_id=job.job_id,
                enabled=self._config.loop_seam_enabled,
                data_class=self._config.loop_data_class,
                notes=(f"loop seam failed: {e}",),
            )
        if result.enabled:
            logger.info(
                "loop seam emitted %d drafts and excluded %d actions for job=%s",
                len(result.drafts),
                len(result.excluded),
                job.job_id,
            )
        return result

    async def _build_result(
        self,
        loop: asyncio.AbstractEventLoop,
        job: JobState,
        request: MeetingProcessRequest,
        tx: dict[str, Any],
        transcript_text: str,
        chars_per_sec: float,
        summary: Mapping[str, Any],
        notion_out: dict[str, Any],
        loop_out: LoopEmitResult,
        summary_quality: object,
        *,
        gate_decision: _SummaryGateDecision | None = None,
    ) -> dict[str, Any]:
        gate = gate_decision or self._summary_gate_decision(summary_quality)
        warnings = list(notion_out.get("warnings", []))
        calendar_update: dict[str, Any] = {"updated": False}
        if request.calendar_id and request.calendar_event_id:
            await job.emit("updating_calendar", 96, "Google Calendar에 회의록 링크 기록")
            try:
                calendar_update = await loop.run_in_executor(
                    None,
                    lambda: google_calendar.append_meeting_link(
                        request.calendar_id or "",
                        request.calendar_event_id or "",
                        notion_out["meeting_url"],
                        (summary.get("meeting") or {}).get("title"),
                    ),
                )
            except Exception as e:
                logger.warning("calendar event update failed: %s", e)
                warnings.append(f"Google Calendar 업데이트 실패: {e}")

        if tx["duration"] > 60 and chars_per_sec < 1.5:
            warnings.insert(
                0,
                f"전사 품질 낮음: {tx['duration']:.0f}초 오디오 -> {len(transcript_text)}자 "
                f"({chars_per_sec:.1f}자/초). 원본 오디오 확인 필요.",
            )

        return {
            "meeting_page_id": notion_out["meeting_page_id"],
            "meeting_url": notion_out["meeting_url"],
            "task_count": len(notion_out["task_ids"]),
            "transcript_duration": tx["duration"],
            "transcript_len": len(transcript_text),
            "transcript_preview": transcript_text[:400],
            "transcription": tx.get("metrics") or {},
            "title": (summary.get("meeting") or {}).get("title"),
            "warnings": warnings,
            "calendar": calendar_update,
            "loop": loop_out.summary(),
            "summary_quality": gate.public_quality,
        }

    def _archive_or_cleanup(self, job: JobState, audio_path: Path) -> None:
        try:
            if self._config.archive_dir:
                self._config.archive_dir.mkdir(parents=True, exist_ok=True)
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                dest = self._config.archive_dir / f"{timestamp}_{job.job_id}_{audio_path.name}"
                shutil.move(str(audio_path), str(dest))
                logger.info("archived audio: %s", dest)
            else:
                audio_path.unlink(missing_ok=True)
        except Exception as e:
            logger.warning("archive/cleanup failed for %s: %s", audio_path, e)
