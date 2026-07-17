from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from services.transcription.auto import AutoTranscriber, choose_backend
from services.transcription.preprocess import PreparedAudio
from services.transcription.types import BackendTranscription, TranscriptionRequest


class _Preprocessor:
    def __init__(self, prepared: PreparedAudio) -> None:
        self.prepared = prepared
        self.calls: list[tuple[Path, bool]] = []

    @contextmanager
    def prepare(self, path: Path, *, enhance_audio: bool):
        self.calls.append((path, enhance_audio))
        yield self.prepared


class _Backend:
    def __init__(
        self,
        result: BackendTranscription | None = None,
        failures: list[Exception] | None = None,
    ) -> None:
        self.result = result
        self.failures = list(failures or [])
        self.calls = 0
        self.resets = 0
        self.reset_failure: Exception | None = None

    def transcribe_wav(self, *_: object) -> BackendTranscription:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        assert self.result is not None
        return self.result

    def reset(self) -> None:
        self.resets += 1
        if self.reset_failure is not None:
            raise self.reset_failure


def _backend_result(*, backend: str, inference_sec: float, cold_start: bool = False) -> BackendTranscription:
    return BackendTranscription(
        text="회의 내용",
        segments=[{"start": 0.0, "end": 10.0, "text": "회의 내용"}],
        backend=backend,
        model="ggml-large-v3-turbo.bin",
        threads=16 if "vulkan" in backend else 12,
        inference_sec=inference_sec,
        cold_start=cold_start,
        extra={"flash_attn": "vulkan" in backend},
    )


class AutoTranscriberTests(unittest.TestCase):
    def test_primary_server_success_preprocesses_once_and_records_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            wav = Path(root) / "prepared.wav"
            wav.write_bytes(b"RIFF")
            preprocessor = _Preprocessor(
                PreparedAudio(wav, duration_sec=300.0, preprocess_sec=2.0, converted=True)
            )
            primary = _Backend(_backend_result(backend="whisper_cpp_vulkan", inference_sec=30.0))
            fallback = _Backend(_backend_result(backend="whisper_cpp_cpu", inference_sec=100.0))
            transcriber = AutoTranscriber(
                preprocessor=preprocessor,
                primary=primary,
                cpu_cli=fallback,
            )

            result = transcriber.transcribe(
                TranscriptionRequest(audio_path=Path("meeting.m4a"), enhance_audio=False)
            )

            self.assertEqual(primary.calls, 1)
            self.assertEqual(fallback.calls, 0)
            self.assertEqual(len(preprocessor.calls), 1)
            self.assertEqual(result.duration, 300.0)
            self.assertEqual(result.metrics.backend, "whisper_cpp_vulkan")
            self.assertAlmostEqual(result.metrics.total_sec, 32.0)
            self.assertAlmostEqual(result.metrics.rtf, 32.0 / 300.0)
            self.assertFalse(result.metrics.extra["fallback_used"])

    def test_server_is_reset_once_then_cpu_cli_runs_once(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            wav = Path(root) / "prepared.wav"
            wav.write_bytes(b"RIFF")
            preprocessor = _Preprocessor(
                PreparedAudio(wav, duration_sec=120.0, preprocess_sec=1.0, converted=True)
            )
            primary = _Backend(
                failures=[RuntimeError("server request failed"), RuntimeError("server retry failed")]
            )
            fallback = _Backend(_backend_result(backend="whisper_cpp_cpu", inference_sec=60.0))
            transcriber = AutoTranscriber(
                preprocessor=preprocessor,
                primary=primary,
                cpu_cli=fallback,
            )

            result = transcriber.transcribe(TranscriptionRequest(audio_path=Path("meeting.m4a")))

            self.assertEqual(primary.calls, 2)
            self.assertEqual(primary.resets, 1)
            self.assertEqual(fallback.calls, 1)
            self.assertEqual(len(preprocessor.calls), 1)
            self.assertEqual(result.metrics.backend, "whisper_cpp_cpu")
            self.assertTrue(result.metrics.extra["fallback_used"])
            self.assertEqual(result.metrics.extra["primary_failures"], 2)

    def test_cpu_fallback_failure_preserves_failure_chain(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            wav = Path(root) / "prepared.wav"
            wav.write_bytes(b"RIFF")
            preprocessor = _Preprocessor(
                PreparedAudio(wav, duration_sec=10.0, preprocess_sec=0.1, converted=True)
            )
            primary = _Backend(failures=[RuntimeError("one"), RuntimeError("two")])
            fallback = _Backend(failures=[RuntimeError("three")])
            transcriber = AutoTranscriber(preprocessor=preprocessor, primary=primary, cpu_cli=fallback)

            with self.assertRaisesRegex(RuntimeError, "primary failed twice.*CPU CLI fallback failed"):
                transcriber.transcribe(TranscriptionRequest(audio_path=Path("meeting.m4a")))

    def test_reset_failure_still_uses_cpu_cli_once(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            wav = Path(root) / "prepared.wav"
            wav.write_bytes(b"RIFF")
            preprocessor = _Preprocessor(
                PreparedAudio(wav, duration_sec=60.0, preprocess_sec=0.5, converted=True)
            )
            primary = _Backend(failures=[RuntimeError("server request failed")])
            primary.reset_failure = RuntimeError("server reset failed")
            fallback = _Backend(_backend_result(backend="whisper_cpp_cpu", inference_sec=20.0))
            transcriber = AutoTranscriber(
                preprocessor=preprocessor,
                primary=primary,
                cpu_cli=fallback,
            )

            result = transcriber.transcribe(
                TranscriptionRequest(audio_path=Path("meeting.m4a"))
            )

            self.assertEqual(primary.calls, 1)
            self.assertEqual(primary.resets, 1)
            self.assertEqual(fallback.calls, 1)
            self.assertEqual(result.metrics.backend, "whisper_cpp_cpu")
            self.assertEqual(result.metrics.extra["primary_failures"], 2)

    def test_backend_choice_uses_valid_cache_then_safe_cpu_default(self) -> None:
        available = {"whisper_cpp_cpu", "whisper_cpp_vulkan"}
        cached = {
            "selected": {
                "backend": "whisper_cpp_vulkan",
                "quality_pass": True,
                "median_warm_rtf": 0.1,
            }
        }

        self.assertEqual(choose_backend("auto", available, cached), "whisper_cpp_vulkan")
        self.assertEqual(choose_backend("auto", available, None), "whisper_cpp_cpu")
        self.assertEqual(
            choose_backend("auto", {"whisper_cpp_vulkan"}, None),
            "whisper_cpp_vulkan",
        )
        self.assertEqual(
            choose_backend("whisper_cpp_vulkan", {"whisper_cpp_cpu"}, None),
            "whisper_cpp_cpu",
        )


if __name__ == "__main__":
    unittest.main()
