from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

import main


class _UploadService:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls = 0

    async def save_audio(self, _: object) -> SimpleNamespace:
        self.calls += 1
        path = self.root / "meeting.wav"
        path.write_bytes(b"RIFF")
        return SimpleNamespace(job_id="job-1", path=path, size=4)


class _JobStore:
    def add(self, job_id: str) -> SimpleNamespace:
        return SimpleNamespace(job_id=job_id)


class _Pipeline:
    def __init__(self) -> None:
        self.requests: list[object] = []
        self.called = asyncio.Event()

    async def run(self, _: object, request: object) -> None:
        self.requests.append(request)
        self.called.set()


class _BenchmarkService:
    def __init__(self) -> None:
        self.calls: list[tuple[object, Path, str, int, str]] = []
        self.called = asyncio.Event()

    async def run(
        self,
        job: object,
        audio_path: Path,
        *,
        glossary: str,
        runs: int,
        language: str,
    ) -> None:
        self.calls.append((job, audio_path, glossary, runs, language))
        self.called.set()


class MainTranscriptionApiTests(unittest.IsolatedAsyncioTestCase):
    async def _post(self, data: dict[str, str]) -> tuple[httpx.Response, _Pipeline]:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        pipeline = _Pipeline()
        transport = httpx.ASGITransport(app=main.app)
        with (
            patch.object(main, "upload_service", _UploadService(root)),
            patch.object(main, "job_store", _JobStore()),
            patch.object(main, "pipeline", pipeline),
        ):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/api/process",
                    files={"file": ("meeting.wav", b"RIFF", "audio/wav")},
                    data=data,
                )
                await asyncio.wait_for(pipeline.called.wait(), timeout=1)
        return response, pipeline

    async def test_existing_process_form_defaults_remain_compatible(self) -> None:
        response, pipeline = await self._post({"meeting_date": "2026-07-11"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"job_id": "job-1", "size": 4})
        request = pipeline.requests[0]
        self.assertEqual(request.audio_profile, "upload")
        self.assertEqual(request.transcription_profile, "balanced")
        self.assertFalse(request.enhance_audio)
        self.assertEqual(request.meeting_note, "")
        self.assertIsNone(request.page_id)
        self.assertIsNone(request.calendar_id)
        self.assertIsNone(request.calendar_event_id)

    async def test_new_process_form_fields_are_optional_extensions(self) -> None:
        response, pipeline = await self._post(
            {
                "meeting_date": "2026-07-11",
                "audio_profile": "mic",
                "transcription_profile": "quality",
                "enhance_audio": "1",
            }
        )

        self.assertEqual(response.status_code, 200)
        request = pipeline.requests[0]
        self.assertEqual(request.audio_profile, "mic")
        self.assertEqual(request.transcription_profile, "quality")
        self.assertTrue(request.enhance_audio)

    async def test_transcription_status_endpoint_is_additive(self) -> None:
        payload = {
            "backend": "whisper_cpp_vulkan",
            "server_running": True,
            "benchmark": {"cached": True},
        }
        transport = httpx.ASGITransport(app=main.app)
        with patch("main.whisper.status", return_value=payload):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/transcription/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), payload)

    async def test_health_legacy_flags_follow_managed_runtime_paths(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        cpu_cli = root / "whisper-cli.exe"
        balanced_model = root / "balanced.bin"
        cpu_cli.write_bytes(b"exe")
        balanced_model.write_bytes(b"model")
        transcription = SimpleNamespace(
            cpu_cli=cpu_cli,
            vulkan_cli=root / "missing-vulkan.exe",
            balanced_model=balanced_model,
            quality_model=root / "missing-quality.bin",
        )
        configured = SimpleNamespace(transcription=transcription)
        transport = httpx.ASGITransport(app=main.app)
        with (
            patch.object(main, "config", configured),
            patch.object(main.whisper, "WHISPER_CLI", root / "legacy-missing.exe"),
            patch.object(main.whisper, "WHISPER_MODEL", root / "legacy-missing.bin"),
            patch("main.whisper.status", return_value={"backend": "whisper_cpp_cpu"}),
        ):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["whisper_cli_exists"])
        self.assertTrue(response.json()["model_exists"])

    async def test_benchmark_upload_reuses_job_status_contract(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        benchmark = _BenchmarkService()
        transport = httpx.ASGITransport(app=main.app)
        with (
            patch.object(main, "upload_service", _UploadService(root)),
            patch.object(main, "job_store", _JobStore()),
            patch.object(main, "benchmark_service", benchmark),
        ):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1",
            ) as client:
                response = await client.post(
                    "/api/transcription/benchmark",
                    files={"file": ("meeting.wav", b"RIFF", "audio/wav")},
                    data={"glossary": "제품명", "runs": "2", "language": "ko"},
                )
                await asyncio.wait_for(benchmark.called.wait(), timeout=1)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"job_id": "job-1", "size": 4})
        self.assertEqual(benchmark.calls[0][2:], ("제품명", 2, "ko"))

    async def test_benchmark_rejects_out_of_range_runs_before_saving(self) -> None:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1",
        ) as client:
            response = await client.post(
                "/api/transcription/benchmark",
                files={"file": ("meeting.wav", b"RIFF", "audio/wav")},
                data={"runs": "0"},
            )

        self.assertEqual(response.status_code, 422)

    async def test_benchmark_rejects_cross_origin_browser_submission(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        uploads = _UploadService(Path(temp.name))
        transport = httpx.ASGITransport(app=main.app)
        with patch.object(main, "upload_service", uploads):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1",
            ) as client:
                response = await client.post(
                    "/api/transcription/benchmark",
                    files={"file": ("meeting.wav", b"RIFF", "audio/wav")},
                    headers={"Origin": "https://untrusted.example"},
                )

        self.assertEqual(response.status_code, 403)
        self.assertEqual(uploads.calls, 0)

    async def test_benchmark_rejects_remote_submission_without_origin(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        uploads = _UploadService(Path(temp.name))
        transport = httpx.ASGITransport(
            app=main.app,
            client=("100.64.0.20", 54321),
        )
        with patch.object(main, "upload_service", uploads):
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://meeting-note.tailnet.ts.net",
            ) as client:
                response = await client.post(
                    "/api/transcription/benchmark",
                    files={"file": ("meeting.wav", b"RIFF", "audio/wav")},
                )

        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json(), {"detail": "local benchmark access only"})
        self.assertEqual(uploads.calls, 0)

    async def test_benchmark_rejects_second_concurrent_submission_before_upload(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        uploads = _UploadService(Path(temp.name))
        acquired = main.benchmark_submission_lock.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            transport = httpx.ASGITransport(app=main.app)
            with patch.object(main, "upload_service", uploads):
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://127.0.0.1",
                ) as client:
                    response = await client.post(
                        "/api/transcription/benchmark",
                        files={"file": ("meeting.wav", b"RIFF", "audio/wav")},
                    )
        finally:
            main.benchmark_submission_lock.release()

        self.assertEqual(response.status_code, 429)
        self.assertEqual(uploads.calls, 0)


if __name__ == "__main__":
    unittest.main()
