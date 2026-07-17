from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from services.transcription.benchmark import (
    BenchmarkCache,
    BenchmarkCandidate,
    BenchmarkRunner,
    evaluate_quality,
)
from services.transcription.types import (
    TranscriptionMetrics,
    TranscriptionResult,
)


def _result(text: str, *, backend: str, rtf: float) -> TranscriptionResult:
    duration = 10.0
    metrics = TranscriptionMetrics.create(
        backend=backend,
        model="model.bin",
        threads=8,
        audio_duration_sec=duration,
        preprocess_sec=1.0,
        inference_sec=duration * rtf - 1.0,
    )
    return TranscriptionResult(
        text=text,
        segments=[{"start": 0.0, "end": duration, "text": text}],
        duration=duration,
        metrics=metrics,
    )


class _SequenceRunner:
    def __init__(self, results: list[TranscriptionResult]) -> None:
        self.results = results
        self.calls = 0

    def __call__(self, _: Path, __: str) -> TranscriptionResult:
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        return result


class TranscriptionQualityTests(unittest.TestCase):
    def test_quality_gate_passes_supported_near_match(self) -> None:
        baseline = "신성씨앤에스 프로젝트 일정은 7월 20일입니다"
        candidate = "신성씨앤에스 프로젝트 일정은 7월 20일 입니다"

        quality = evaluate_quality(
            candidate,
            baseline,
            glossary="신성씨앤에스, 프로젝트",
            duration_sec=60.0,
            min_similarity=0.88,
            max_glossary_recall_drop=0.05,
        )

        self.assertTrue(quality["pass"])
        self.assertGreaterEqual(quality["similarity_to_baseline"], 0.88)
        self.assertEqual(quality["glossary_recall"], 1.0)
        self.assertFalse(quality["sparse"])

    def test_quality_gate_rejects_glossary_loss_and_repetition(self) -> None:
        baseline = "신성씨앤에스 제품 알파 일정 검토 완료"
        candidate = "제품 일정 " * 30

        quality = evaluate_quality(
            candidate,
            baseline,
            glossary="신성씨앤에스, 알파",
            duration_sec=120.0,
            min_similarity=0.88,
            max_glossary_recall_drop=0.05,
        )

        self.assertFalse(quality["pass"])
        self.assertLess(quality["glossary_recall"], quality["baseline_glossary_recall"])
        self.assertGreater(quality["duplicate_ratio"], 0.1)

    def test_runner_uses_warmup_plus_two_runs_and_writes_redacted_reports(self) -> None:
        baseline_text = "신성씨앤에스 프로젝트 일정 검토를 완료했습니다"
        baseline_runner = _SequenceRunner([_result(baseline_text, backend="baseline", rtf=0.5)])
        candidate_runner = _SequenceRunner(
            [
                _result(baseline_text, backend="whisper_cpp_vulkan", rtf=0.20),
                _result(baseline_text, backend="whisper_cpp_vulkan", rtf=0.12),
                _result(baseline_text, backend="whisper_cpp_vulkan", rtf=0.10),
            ]
        )
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            audio_path = root_path / "private meeting.wav"
            audio_path.write_bytes(b"RIFF")
            cache = BenchmarkCache(root_path / "cache.json")
            runner = BenchmarkRunner(
                output_dir=root_path / "reports",
                cache=cache,
                fingerprint="fingerprint",
                min_similarity=0.88,
                max_glossary_recall_drop=0.05,
            )
            candidate = BenchmarkCandidate(
                name="vulkan-f16-t16-flash",
                backend="whisper_cpp_vulkan",
                profile="balanced",
                model="model.bin",
                threads=16,
                flash_attn=True,
                run=candidate_runner,
            )

            report = runner.run(
                audio_path=audio_path,
                glossary="신성씨앤에스",
                baseline=baseline_runner,
                candidates=[candidate],
                runs=2,
                on_ac_power=True,
            )

            self.assertEqual(baseline_runner.calls, 1)
            self.assertEqual(candidate_runner.calls, 3)
            self.assertAlmostEqual(report["selected"]["median_warm_rtf"], 0.11)
            self.assertAlmostEqual(
                report["selected"]["improvement_vs_baseline_pct"],
                78.0,
            )
            self.assertEqual(
                report["performance_target"],
                {
                    "minimum_improvement_pct": 25.0,
                    "selected_improvement_pct": 78.0,
                    "met": True,
                },
            )
            json_path = Path(report["report_json"])
            markdown_path = Path(report["report_markdown"])
            raw_json = json_path.read_text(encoding="utf-8")
            raw_markdown = markdown_path.read_text(encoding="utf-8")
            self.assertNotIn(str(audio_path), raw_json)
            self.assertNotIn(str(audio_path), raw_markdown)
            self.assertNotIn(baseline_text, raw_json)
            self.assertNotIn(baseline_text, raw_markdown)
            cached = cache.load("fingerprint")
            self.assertEqual(cached["selected"]["backend"], "whisper_cpp_vulkan")
            self.assertEqual(cached["measured_at"], report["measured_at"])
            parsed = json.loads(raw_json)
            self.assertEqual(parsed["candidates"][0]["transcript_chars"], len(baseline_text))
            self.assertIn("cold_start_sec", parsed["candidates"][0])
            self.assertIn("Improvement", raw_markdown)
            self.assertIn("25% target: met", raw_markdown)

    def test_failed_rebenchmark_invalidates_previous_selection(self) -> None:
        baseline_text = "신성씨앤에스 프로젝트 일정 검토를 완료했습니다"
        rejected_text = "전혀 다른 내용"
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            cache = BenchmarkCache(root_path / "cache.json")
            cache.save(
                "fingerprint",
                {
                    "selected": {
                        "backend": "whisper_cpp_vulkan",
                        "quality_pass": True,
                        "median_warm_rtf": 0.1,
                    }
                },
            )
            runner = BenchmarkRunner(
                output_dir=root_path / "reports",
                cache=cache,
                fingerprint="fingerprint",
                min_similarity=0.88,
                max_glossary_recall_drop=0.05,
            )
            candidate = BenchmarkCandidate(
                name="rejected",
                backend="whisper_cpp_vulkan",
                profile="balanced",
                model="model.bin",
                threads=16,
                flash_attn=True,
                run=_SequenceRunner(
                    [_result(rejected_text, backend="whisper_cpp_vulkan", rtf=0.1)]
                ),
            )

            report = runner.run(
                audio_path=root_path / "meeting.wav",
                glossary="",
                baseline=_SequenceRunner(
                    [_result(baseline_text, backend="baseline", rtf=0.5)]
                ),
                candidates=[candidate],
                runs=2,
            )

            self.assertIsNone(report["selected"])
            cached = cache.load("fingerprint")
            self.assertIsNotNone(cached)
            self.assertIsNone(cached["selected"])
            self.assertEqual(cached["candidates"][0]["quality_pass"], False)


if __name__ == "__main__":
    unittest.main()
