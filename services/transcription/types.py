"""Backend-neutral transcription value objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class TranscriptionRequest:
    audio_path: Path
    language: str = "ko"
    initial_prompt: str = ""
    audio_profile: str = "upload"
    transcription_profile: str = "balanced"
    enhance_audio: bool = False


@dataclass
class TranscriptionMetrics:
    backend: str
    model: str
    threads: int
    audio_duration_sec: float
    preprocess_sec: float
    inference_sec: float
    total_sec: float
    rtf: float
    cold_start_sec: float = 0.0
    cold_start: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        backend: str,
        model: str,
        threads: int,
        audio_duration_sec: float,
        preprocess_sec: float,
        inference_sec: float,
        cold_start_sec: float = 0.0,
        cold_start: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> "TranscriptionMetrics":
        total_sec = max(0.0, preprocess_sec) + max(0.0, inference_sec)
        rtf = total_sec / audio_duration_sec if audio_duration_sec > 0 else 0.0
        return cls(
            backend=backend,
            model=model,
            threads=max(1, int(threads)),
            audio_duration_sec=max(0.0, float(audio_duration_sec)),
            preprocess_sec=max(0.0, float(preprocess_sec)),
            inference_sec=max(0.0, float(inference_sec)),
            total_sec=total_sec,
            rtf=rtf,
            cold_start_sec=max(0.0, float(cold_start_sec)),
            cold_start=cold_start,
            extra=dict(extra or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranscriptionResult:
    text: str
    segments: list[dict[str, Any]]
    duration: float
    metrics: TranscriptionMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "segments": self.segments,
            "duration": self.duration,
            "metrics": self.metrics.to_dict(),
        }


@dataclass
class BackendTranscription:
    text: str
    segments: list[dict[str, Any]]
    backend: str
    model: str
    threads: int
    inference_sec: float
    cold_start: bool
    cold_start_sec: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class Transcriber(Protocol):
    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResult:
        ...
