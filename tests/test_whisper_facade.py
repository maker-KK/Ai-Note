from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services import whisper
from services.transcription.types import (
    TranscriptionMetrics,
    TranscriptionRequest,
    TranscriptionResult,
)


class _Runtime:
    def __init__(self) -> None:
        self.requests: list[TranscriptionRequest] = []
        self.started = 0
        self.stopped = 0

    def start(self) -> None:
        self.started += 1

    def shutdown(self) -> None:
        self.stopped += 1

    def status(self) -> dict[str, object]:
        return {"backend": "whisper_cpp_vulkan", "server_running": True}

    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResult:
        self.requests.append(request)
        metrics = TranscriptionMetrics.create(
            backend="whisper_cpp_vulkan",
            model="turbo.bin",
            threads=16,
            audio_duration_sec=30.0,
            preprocess_sec=1.0,
            inference_sec=4.0,
        )
        return TranscriptionResult(
            text="회의 내용",
            segments=[{"start": 0.0, "end": 2.0, "text": "회의 내용"}],
            duration=30.0,
            metrics=metrics,
        )


class WhisperFacadeTests(unittest.TestCase):
    def tearDown(self) -> None:
        whisper.configure_runtime(None)

    def test_legacy_signature_and_result_keys_are_preserved(self) -> None:
        runtime = _Runtime()
        whisper.configure_runtime(runtime)
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "meeting.wav"
            audio.write_bytes(b"RIFF")

            result = whisper.transcribe(audio, language="ko", initial_prompt="용어")

            self.assertEqual(result["text"], "회의 내용")
            self.assertIn("segments", result)
            self.assertEqual(result["duration"], 30.0)
            self.assertEqual(result["metrics"]["backend"], "whisper_cpp_vulkan")
            request = runtime.requests[0]
            self.assertEqual(request.audio_profile, "upload")
            self.assertEqual(request.transcription_profile, "balanced")
            self.assertFalse(request.enhance_audio)

    def test_extended_fields_are_forwarded_without_changing_legacy_parameters(self) -> None:
        runtime = _Runtime()
        whisper.configure_runtime(runtime)
        with tempfile.TemporaryDirectory() as root:
            audio = Path(root) / "meeting.webm"
            audio.write_bytes(b"webm")

            whisper.transcribe(
                audio,
                language="ko",
                initial_prompt="제품명",
                audio_profile="mic",
                transcription_profile="quality",
                enhance_audio=True,
            )

            request = runtime.requests[0]
            self.assertEqual(request.audio_path, audio.resolve())
            self.assertEqual(request.audio_profile, "mic")
            self.assertEqual(request.transcription_profile, "quality")
            self.assertTrue(request.enhance_audio)

    def test_lifecycle_and_status_delegate_to_configured_runtime(self) -> None:
        runtime = _Runtime()
        whisper.configure_runtime(runtime)

        whisper.start()
        status = whisper.status()
        whisper.shutdown()

        self.assertEqual(runtime.started, 1)
        self.assertEqual(runtime.stopped, 1)
        self.assertEqual(status["backend"], "whisper_cpp_vulkan")

    def test_reload_swaps_runtime_and_stops_previous_instance(self) -> None:
        previous = _Runtime()
        replacement = _Runtime()
        whisper.configure_runtime(previous)
        with tempfile.TemporaryDirectory() as root:
            config = whisper.TranscriptionConfig.from_env(
                Path(root), env={"LOCALAPPDATA": root}
            )
            whisper.configure(config)
            with patch("services.whisper.build_runtime", return_value=replacement):
                whisper.reload()

        self.assertEqual(previous.stopped, 1)
        self.assertEqual(replacement.started, 1)
        self.assertEqual(whisper.status()["backend"], "whisper_cpp_vulkan")


if __name__ == "__main__":
    unittest.main()
