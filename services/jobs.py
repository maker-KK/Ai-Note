"""In-memory job state and SSE event handling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any


@dataclass
class JobState:
    job_id: str
    stage: str = "queued"
    progress: int = 0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    finished: bool = False

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "finished": self.finished,
        }

    async def emit(
        self,
        stage: str,
        progress: int,
        message: str = "",
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        self.stage = stage
        self.progress = progress
        self.message = message
        if result is not None:
            self.result = result
        if error is not None:
            self.error = error
        await self.events.put(self.snapshot())

    async def finish(self) -> None:
        self.finished = True
        await self.events.put(None)


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}

    def add(self, job_id: str) -> JobState:
        job = JobState(job_id=job_id)
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> JobState | None:
        return self._jobs.get(job_id)
