from __future__ import annotations

import asyncio
import tempfile
import threading
import unittest
from pathlib import Path

from services.transcription.benchmark_service import TranscriptionBenchmarkService
from services.transcription.config import TranscriptionConfig


class _Job:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []
        self.finished = False

    async def emit(
        self,
        stage: str,
        progress: int,
        message: str = "",
        **payload: object,
    ) -> None:
        self.events.append(
            {"stage": stage, "progress": progress, "message": message, **payload}
        )

    async def finish(self) -> None:
        self.finished = True


class BenchmarkServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_benchmark_shares_gate_and_deletes_uploaded_audio(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            audio = root_path / "meeting.wav"
            audio.write_bytes(b"RIFF")
            config = TranscriptionConfig.from_env(root_path, env={"LOCALAPPDATA": root})
            gate = asyncio.Semaphore(1)
            await gate.acquire()
            started = threading.Event()
            activated = threading.Event()
            lifecycle: list[str] = []

            def run_benchmark(**kwargs: object) -> dict[str, object]:
                lifecycle.append("run")
                started.set()
                self.assertEqual(kwargs["audio_path"], audio)
                self.assertNotIn("meeting.wav", str(kwargs.get("glossary", "")))
                return {
                    "selected": {"name": "cpu", "median_warm_rtf": 0.2},
                    "report_json": str(root_path / "report.json"),
                    "report_markdown": str(root_path / "report.md"),
                }

            service = TranscriptionBenchmarkService(
                config,
                gate,
                run_benchmark=run_benchmark,
                prepare_runtime=lambda: lifecycle.append("prepare"),
                activate_selection=lambda: (lifecycle.append("activate"), activated.set()),
            )
            job = _Job()
            task = asyncio.create_task(
                service.run(job, audio, glossary="용어", runs=2, language="ko")
            )
            await asyncio.sleep(0.05)
            self.assertFalse(started.is_set())

            gate.release()
            await task

            self.assertTrue(started.is_set())
            self.assertTrue(activated.is_set())
            self.assertEqual(lifecycle, ["prepare", "run", "activate"])
            self.assertTrue(job.finished)
            self.assertFalse(audio.exists())
            self.assertEqual(job.events[-1]["stage"], "done")
            self.assertEqual(job.events[-1]["result"]["selected"]["name"], "cpu")

    async def test_failed_benchmark_emits_error_and_still_deletes_audio(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            audio = root_path / "meeting.wav"
            audio.write_bytes(b"RIFF")
            config = TranscriptionConfig.from_env(root_path, env={"LOCALAPPDATA": root})
            lifecycle: list[str] = []

            def fail(**_: object) -> dict[str, object]:
                lifecycle.append("run")
                raise RuntimeError("benchmark failed")

            service = TranscriptionBenchmarkService(
                config,
                asyncio.Semaphore(1),
                run_benchmark=fail,
                prepare_runtime=lambda: lifecycle.append("prepare"),
                activate_selection=lambda: lifecycle.append("activate"),
            )
            job = _Job()

            await service.run(job, audio, glossary="", runs=1, language="ko")

            self.assertFalse(audio.exists())
            self.assertTrue(job.finished)
            self.assertEqual(job.events[-1]["stage"], "error")
            self.assertEqual(job.events[-1]["error"], "benchmark failed")
            self.assertEqual(lifecycle, ["prepare", "run", "activate"])


if __name__ == "__main__":
    unittest.main()
