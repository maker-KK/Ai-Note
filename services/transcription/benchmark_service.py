"""Async job adapter for user-triggered transcription benchmarks."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Callable

from services.jobs import JobState
from services.transcription.benchmark_runtime import run_configured_benchmark
from services.transcription.config import TranscriptionConfig


logger = logging.getLogger("whisper-recorder.transcription.benchmark")
BenchmarkCallable = Callable[..., dict[str, Any]]
ActivationCallable = Callable[[], None]


class TranscriptionBenchmarkService:
    def __init__(
        self,
        config: TranscriptionConfig,
        transcription_semaphore: asyncio.Semaphore,
        *,
        run_benchmark: BenchmarkCallable = run_configured_benchmark,
        prepare_runtime: ActivationCallable | None = None,
        activate_selection: ActivationCallable | None = None,
    ) -> None:
        self._config = config
        self._transcription_semaphore = transcription_semaphore
        self._run_benchmark = run_benchmark
        self._prepare_runtime = prepare_runtime
        self._activate_selection = activate_selection

    async def run(
        self,
        job: JobState,
        audio_path: Path,
        *,
        glossary: str,
        runs: int,
        language: str,
    ) -> None:
        try:
            await job.emit("benchmarking", 5, "성능 벤치마크 대기")
            async with self._transcription_semaphore:
                try:
                    if self._prepare_runtime is not None:
                        await asyncio.to_thread(self._prepare_runtime)
                    await job.emit("benchmarking", 10, "기준 전사 및 후보 측정 시작")
                    result = await asyncio.to_thread(
                        self._run_benchmark,
                        config=self._config,
                        audio_path=audio_path,
                        glossary=glossary,
                        runs=runs,
                        language=language,
                    )
                finally:
                    if self._activate_selection is not None:
                        await asyncio.to_thread(self._activate_selection)
            selected = result.get("selected")
            message = "벤치마크 완료" if selected else "품질 기준을 통과한 후보 없음"
            await job.emit("done", 100, message, result=result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("transcription benchmark failed")
            await job.emit("error", 0, f"벤치마크 실패: {exc}", error=str(exc))
        finally:
            audio_path.unlink(missing_ok=True)
            await job.finish()
