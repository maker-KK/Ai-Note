"""Persistent benchmark selection data and quality-gated candidate choice."""

from __future__ import annotations

import json
import os
import re
import statistics
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Iterable

from services.transcription.types import TranscriptionResult


PERFORMANCE_TARGET_IMPROVEMENT_PCT = 25.0


class BenchmarkCache:
    SCHEMA_VERSION = 1

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self, fingerprint: str) -> dict[str, Any] | None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None
        if raw.get("schema_version") != self.SCHEMA_VERSION:
            return None
        if raw.get("fingerprint") != fingerprint:
            return None
        payload = raw.get("payload")
        return payload if isinstance(payload, dict) else None

    def save(self, fingerprint: str, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema_version": self.SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "measured_at": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        temporary = self.path.with_name(f"{self.path.name}.tmp")
        temporary.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


def select_best_candidate(candidates: Iterable[dict[str, Any]]) -> dict[str, Any]:
    valid = [
        candidate
        for candidate in candidates
        if candidate.get("quality_pass") is True
        and isinstance(candidate.get("median_warm_rtf"), (int, float))
    ]
    if not valid:
        raise ValueError("no benchmark candidate passed the quality gate")
    return min(valid, key=lambda candidate: float(candidate["median_warm_rtf"]))


def _normalized_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _glossary_terms(glossary: str) -> list[str]:
    terms: list[str] = []
    for raw in re.split(r"[,;\n\r]+", glossary or ""):
        term = raw.strip().lstrip("-*# ").strip()
        if term:
            terms.append(term)
    return list(dict.fromkeys(terms))


def _glossary_recall(text: str, terms: list[str]) -> float:
    if not terms:
        return 1.0
    normalized = _normalized_text(text)
    matches = sum(1 for term in terms if _normalized_text(term) in normalized)
    return matches / len(terms)


def _duplicate_ratio(text: str) -> float:
    tokens = re.findall(r"[\w가-힣]+", unicodedata.normalize("NFKC", text).casefold())
    if len(tokens) < 6:
        return 0.0
    trigrams = [tuple(tokens[index : index + 3]) for index in range(len(tokens) - 2)]
    unique = len(set(trigrams))
    return max(0.0, 1.0 - unique / len(trigrams))


_HALLUCINATION_PATTERNS = (
    "한글자막",
    "자막 제공",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
)


def _hallucination_count(text: str) -> int:
    lowered = unicodedata.normalize("NFKC", text).casefold()
    return sum(lowered.count(pattern.casefold()) for pattern in _HALLUCINATION_PATTERNS)


def evaluate_quality(
    candidate_text: str,
    baseline_text: str,
    *,
    glossary: str,
    duration_sec: float,
    min_similarity: float,
    max_glossary_recall_drop: float,
    max_duplicate_ratio: float = 0.15,
) -> dict[str, Any]:
    candidate_normalized = _normalized_text(candidate_text)
    baseline_normalized = _normalized_text(baseline_text)
    similarity = (
        SequenceMatcher(None, baseline_normalized, candidate_normalized).ratio()
        if baseline_normalized and candidate_normalized
        else 0.0
    )
    terms = _glossary_terms(glossary)
    baseline_recall = _glossary_recall(baseline_text, terms)
    candidate_recall = _glossary_recall(candidate_text, terms)
    duplicate_ratio = _duplicate_ratio(candidate_text)
    sparse = duration_sec > 60 and len(candidate_normalized) / duration_sec < 1.5
    hallucinations = _hallucination_count(candidate_text)
    baseline_hallucinations = _hallucination_count(baseline_text)
    quality_pass = (
        bool(candidate_normalized)
        and similarity >= min_similarity
        and candidate_recall + max_glossary_recall_drop >= baseline_recall
        and duplicate_ratio <= max_duplicate_ratio
        and not sparse
        and hallucinations <= baseline_hallucinations
    )
    return {
        "pass": quality_pass,
        "similarity_to_baseline": round(similarity, 6),
        "glossary_recall": round(candidate_recall, 6),
        "baseline_glossary_recall": round(baseline_recall, 6),
        "duplicate_ratio": round(duplicate_ratio, 6),
        "sparse": sparse,
        "hallucination_count": hallucinations,
        "baseline_hallucination_count": baseline_hallucinations,
    }


@dataclass(frozen=True)
class BenchmarkCandidate:
    name: str
    backend: str
    profile: str
    model: str
    threads: int
    flash_attn: bool
    run: Callable[[Path, str], TranscriptionResult]
    close: Callable[[], None] | None = None


class BenchmarkRunner:
    def __init__(
        self,
        *,
        output_dir: Path,
        cache: BenchmarkCache,
        fingerprint: str,
        min_similarity: float,
        max_glossary_recall_drop: float,
    ) -> None:
        self.output_dir = output_dir
        self.cache = cache
        self.fingerprint = fingerprint
        self.min_similarity = min_similarity
        self.max_glossary_recall_drop = max_glossary_recall_drop

    def run(
        self,
        *,
        audio_path: Path,
        glossary: str,
        baseline: Callable[[Path, str], TranscriptionResult],
        candidates: list[BenchmarkCandidate],
        runs: int = 2,
        on_ac_power: bool | None = None,
    ) -> dict[str, Any]:
        measured_runs = max(1, int(runs))
        baseline_result = baseline(audio_path, glossary)
        candidate_records: list[dict[str, Any]] = []

        for candidate in candidates:
            try:
                warmup = candidate.run(audio_path, glossary)
                results = [candidate.run(audio_path, glossary) for _ in range(measured_runs)]
            except Exception as exc:  # noqa: BLE001
                candidate_records.append(
                    {
                        "name": candidate.name,
                        "backend": candidate.backend,
                        "profile": candidate.profile,
                        "model": candidate.model,
                        "threads": candidate.threads,
                        "flash_attn": candidate.flash_attn,
                        "quality_pass": False,
                        "error": type(exc).__name__,
                    }
                )
                continue
            finally:
                if candidate.close is not None:
                    with suppress(Exception):
                        candidate.close()

            qualities = [
                evaluate_quality(
                    result.text,
                    baseline_result.text,
                    glossary=glossary,
                    duration_sec=result.duration,
                    min_similarity=self.min_similarity,
                    max_glossary_recall_drop=self.max_glossary_recall_drop,
                )
                for result in results
            ]
            quality = {
                "pass": all(item["pass"] for item in qualities),
                "similarity_to_baseline": min(
                    item["similarity_to_baseline"] for item in qualities
                ),
                "glossary_recall": min(item["glossary_recall"] for item in qualities),
                "baseline_glossary_recall": qualities[0]["baseline_glossary_recall"],
                "duplicate_ratio": max(item["duplicate_ratio"] for item in qualities),
                "sparse": any(item["sparse"] for item in qualities),
                "hallucination_count": max(
                    item["hallucination_count"] for item in qualities
                ),
            }
            median_warm_rtf = statistics.median(
                result.metrics.rtf for result in results
            )
            baseline_rtf = baseline_result.metrics.rtf
            improvement_pct = (
                round((1.0 - median_warm_rtf / baseline_rtf) * 100.0, 3)
                if baseline_rtf > 0
                else None
            )
            record = {
                "name": candidate.name,
                "backend": candidate.backend,
                "profile": candidate.profile,
                "model": candidate.model,
                "threads": candidate.threads,
                "flash_attn": candidate.flash_attn,
                "audio_duration_sec": statistics.median(
                    result.metrics.audio_duration_sec for result in results
                ),
                "preprocess_sec": statistics.median(
                    result.metrics.preprocess_sec for result in results
                ),
                "cold_start_sec": warmup.metrics.cold_start_sec,
                "inference_sec": statistics.median(
                    result.metrics.inference_sec for result in results
                ),
                "total_sec": statistics.median(
                    result.metrics.total_sec for result in results
                ),
                "median_warm_rtf": median_warm_rtf,
                "improvement_vs_baseline_pct": improvement_pct,
                "performance_target_met": bool(
                    improvement_pct is not None
                    and improvement_pct >= PERFORMANCE_TARGET_IMPROVEMENT_PCT
                ),
                "transcript_chars": min(len(result.text) for result in results),
                "quality": quality,
                "quality_pass": quality["pass"],
                "runs": measured_runs,
            }
            candidate_records.append(record)

        valid = [record for record in candidate_records if record.get("quality_pass")]
        selected_record = (
            min(valid, key=lambda item: float(item["median_warm_rtf"]))
            if valid
            else None
        )
        selected = self._cache_record(selected_record) if selected_record else None
        selected_improvement = (
            selected.get("improvement_vs_baseline_pct") if selected else None
        )
        report_payload = {
            "schema_version": 1,
            "measured_at": datetime.now(timezone.utc).isoformat(),
            "on_ac_power": on_ac_power,
            "baseline": {
                "backend": baseline_result.metrics.backend,
                "model": baseline_result.metrics.model,
                "audio_duration_sec": baseline_result.duration,
                "threads": baseline_result.metrics.threads,
                "legacy_full_filters": True,
                "total_sec": baseline_result.metrics.total_sec,
                "rtf": baseline_result.metrics.rtf,
                "transcript_chars": len(baseline_result.text),
            },
            "candidates": candidate_records,
            "selected": selected,
            "performance_target": {
                "minimum_improvement_pct": PERFORMANCE_TARGET_IMPROVEMENT_PCT,
                "selected_improvement_pct": selected_improvement,
                "met": bool(
                    isinstance(selected_improvement, (int, float))
                    and selected_improvement >= PERFORMANCE_TARGET_IMPROVEMENT_PCT
                ),
            },
        }
        report_json, report_markdown = self._write_reports(report_payload)

        cache_payload: dict[str, Any] = {
            "measured_at": report_payload["measured_at"],
            "selected": selected,
            "candidates": [self._cache_record(record) for record in candidate_records],
        }
        cpu_candidates = [
            record
            for record in valid
            if record.get("backend") == "whisper_cpp_cpu"
        ]
        if cpu_candidates:
            cache_payload["cpu_fallback"] = self._cache_record(
                min(cpu_candidates, key=lambda item: float(item["median_warm_rtf"]))
            )
        self.cache.save(self.fingerprint, cache_payload)

        returned = dict(report_payload)
        returned["report_json"] = str(report_json)
        returned["report_markdown"] = str(report_markdown)
        return returned

    @staticmethod
    def _cache_record(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": record.get("name"),
            "backend": record.get("backend"),
            "profile": record.get("profile"),
            "model": record.get("model"),
            "threads": record.get("threads"),
            "flash_attn": record.get("flash_attn"),
            "median_warm_rtf": record.get("median_warm_rtf"),
            "improvement_vs_baseline_pct": record.get(
                "improvement_vs_baseline_pct"
            ),
            "performance_target_met": bool(record.get("performance_target_met")),
            "quality_pass": bool(record.get("quality_pass")),
        }

    def _write_reports(self, report: dict[str, Any]) -> tuple[Path, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
        json_path = self.output_dir / f"{stamp}.json"
        markdown_path = self.output_dir / f"{stamp}.md"
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        lines = [
            "# Transcription Benchmark",
            "",
            f"Measured at: {report['measured_at']}",
            f"AC power: {report['on_ac_power']}",
            "Baseline: {backend}, {model}, {threads} threads, RTF {rtf:.4f}".format(
                backend=report["baseline"].get("backend", ""),
                model=report["baseline"].get("model", ""),
                threads=report["baseline"].get("threads", ""),
                rtf=float(report["baseline"].get("rtf") or 0.0),
            ),
            "",
            "| Candidate | Backend | Model | Threads | Flash | Warm RTF | Improvement | Quality |",
            "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
        for candidate in report["candidates"]:
            rtf = candidate.get("median_warm_rtf")
            rtf_text = f"{float(rtf):.4f}" if isinstance(rtf, (int, float)) else "n/a"
            improvement = candidate.get("improvement_vs_baseline_pct")
            improvement_text = (
                f"{float(improvement):.1f}%"
                if isinstance(improvement, (int, float))
                else "n/a"
            )
            lines.append(
                "| {name} | {backend} | {model} | {threads} | {flash} | {rtf} | {improvement} | {quality} |".format(
                    name=candidate.get("name", ""),
                    backend=candidate.get("backend", ""),
                    model=candidate.get("model", ""),
                    threads=candidate.get("threads", ""),
                    flash=candidate.get("flash_attn", ""),
                    rtf=rtf_text,
                    improvement=improvement_text,
                    quality="pass" if candidate.get("quality_pass") else "fail",
                )
            )
        selected = report.get("selected")
        target = report["performance_target"]
        lines.extend(
            [
                "",
                "Selected: " + (str(selected.get("name")) if selected else "none"),
                "25% target: " + ("met" if target.get("met") else "not met"),
                "",
                "Reports intentionally omit source paths, transcripts, prompts, and credentials.",
            ]
        )
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, markdown_path
