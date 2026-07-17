from __future__ import annotations

import asyncio
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from services.app_config import AppConfig
from services.pipeline import MeetingPipeline, MeetingProcessRequest
from services.transcription.config import TranscriptionConfig


class _Job:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, str]] = []

    async def emit(self, stage: str, progress: int, message: str = "", **_: object) -> None:
        self.events.append((stage, progress, message))


class PipelineTranscriptionTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcription_concurrency_is_limited_to_one(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            tx_config = replace(
                TranscriptionConfig.from_env(root_path, env={"LOCALAPPDATA": root}),
                max_concurrency=1,
            )
            config = AppConfig(
                upload_dir=root_path / "uploads",
                static_dir=root_path / "static",
                max_file_mb=500,
                transcription=tx_config,
            )
            pipeline = MeetingPipeline(config)
            first_started = threading.Event()
            release_first = threading.Event()
            lock = threading.Lock()
            active = 0
            max_active = 0
            call_count = 0

            def fake_transcribe(*_: object, **__: object) -> dict[str, object]:
                nonlocal active, max_active, call_count
                with lock:
                    call_count += 1
                    current = call_count
                    active += 1
                    max_active = max(max_active, active)
                if current == 1:
                    first_started.set()
                    release_first.wait(timeout=2)
                time.sleep(0.02)
                with lock:
                    active -= 1
                return {
                    "text": "회의 내용",
                    "segments": [{"start": 0.0, "end": 1.0, "text": "회의 내용"}],
                    "duration": 10.0,
                    "metrics": {
                        "backend": "whisper_cpp_cpu",
                        "model": "model.bin",
                        "threads": 12,
                        "audio_duration_sec": 10.0,
                        "preprocess_sec": 0.1,
                        "inference_sec": 1.0,
                        "total_sec": 1.1,
                        "rtf": 0.11,
                    },
                }

            request = MeetingProcessRequest(
                audio_path=root_path / "meeting.wav",
                meeting_date="2026-07-11",
                participants_csv="",
                project_hint="test",
                glossary="",
                prior_context="",
            )
            loop = asyncio.get_running_loop()
            with patch("services.pipeline.whisper.transcribe", side_effect=fake_transcribe):
                first = asyncio.create_task(pipeline._transcribe(loop, _Job(), request))
                await asyncio.to_thread(first_started.wait, 1)
                second = asyncio.create_task(pipeline._transcribe(loop, _Job(), request))
                await asyncio.sleep(0.05)
                self.assertEqual(call_count, 1)
                release_first.set()
                await asyncio.gather(first, second)

            self.assertEqual(max_active, 1)

    async def test_request_source_profile_and_enhancement_reach_facade(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            tx_config = TranscriptionConfig.from_env(root_path, env={"LOCALAPPDATA": root})
            config = AppConfig(
                upload_dir=root_path / "uploads",
                static_dir=root_path / "static",
                max_file_mb=500,
                transcription=tx_config,
            )
            pipeline = MeetingPipeline(config)
            request = MeetingProcessRequest(
                audio_path=root_path / "meeting.wav",
                meeting_date="2026-07-11",
                participants_csv="",
                project_hint="test",
                glossary="용어",
                prior_context="",
                audio_profile="mic",
                transcription_profile="quality",
                enhance_audio=True,
            )
            captured: dict[str, object] = {}

            def fake_transcribe(path: Path, **kwargs: object) -> dict[str, object]:
                captured["path"] = path
                captured.update(kwargs)
                return {
                    "text": "회의 내용",
                    "segments": [],
                    "duration": 10.0,
                    "metrics": {"rtf": 0.1},
                }

            with patch("services.pipeline.whisper.transcribe", side_effect=fake_transcribe):
                await pipeline._transcribe(asyncio.get_running_loop(), _Job(), request)

            self.assertEqual(captured["audio_profile"], "mic")
            self.assertEqual(captured["transcription_profile"], "quality")
            self.assertIs(captured["enhance_audio"], True)


if __name__ == "__main__":
    unittest.main()
