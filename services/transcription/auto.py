"""Preprocessing, persistent-server retry, and CPU CLI fallback orchestration."""

from __future__ import annotations

import threading
from typing import Any, Iterable, Protocol

from services.transcription.preprocess import AudioPreprocessor
from services.transcription.profiles import get_profile
from services.transcription.types import (
    BackendTranscription,
    TranscriptionMetrics,
    TranscriptionRequest,
    TranscriptionResult,
)


class Backend(Protocol):
    def transcribe_wav(self, wav_path: Any, request: Any, profile: Any) -> BackendTranscription:
        ...


def choose_backend(
    configured_backend: str,
    available_backends: Iterable[str],
    cache_payload: dict[str, Any] | None,
) -> str:
    available = set(available_backends)
    if not available:
        raise RuntimeError("no transcription backend is available")
    configured = (configured_backend or "auto").strip().lower()
    if configured != "auto" and configured in available:
        return configured
    if configured == "auto" and cache_payload:
        selected = cache_payload.get("selected")
        if isinstance(selected, dict):
            backend = str(selected.get("backend") or "")
            if backend in available and selected.get("quality_pass") is True:
                return backend
    for safe_backend in ("whisper_cpp_cpu", "whisper_cpp_cli"):
        if safe_backend in available:
            return safe_backend
    if "whisper_cpp_vulkan" in available:
        return "whisper_cpp_vulkan"
    return sorted(available)[0]


class AutoTranscriber:
    def __init__(
        self,
        *,
        preprocessor: AudioPreprocessor,
        primary: Backend | None,
        cpu_cli: Backend,
    ) -> None:
        self._preprocessor = preprocessor
        self._primary = primary
        self._cpu_cli = cpu_cli
        self._last_metrics: TranscriptionMetrics | None = None
        self._lock = threading.Lock()

    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResult:
        profile = get_profile(request.transcription_profile)
        with self._preprocessor.prepare(
            request.audio_path,
            enhance_audio=request.enhance_audio,
        ) as prepared:
            failures: list[Exception] = []
            backend_result: BackendTranscription | None = None
            fallback_used = False

            if self._primary is not None:
                try:
                    backend_result = self._primary.transcribe_wav(
                        prepared.path, request, profile
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(exc)
                    reset = getattr(self._primary, "reset", None)
                    reset_succeeded = True
                    if callable(reset):
                        try:
                            reset()
                        except Exception as reset_exc:  # noqa: BLE001
                            failures.append(reset_exc)
                            reset_succeeded = False
                    if reset_succeeded:
                        try:
                            backend_result = self._primary.transcribe_wav(
                                prepared.path, request, profile
                            )
                        except Exception as retry_exc:  # noqa: BLE001
                            failures.append(retry_exc)

            if backend_result is None:
                fallback_used = self._primary is not None
                try:
                    backend_result = self._cpu_cli.transcribe_wav(
                        prepared.path, request, profile
                    )
                except Exception as fallback_exc:  # noqa: BLE001
                    if len(failures) >= 2:
                        raise RuntimeError(
                            "primary failed twice; CPU CLI fallback failed: "
                            f"{fallback_exc}"
                        ) from fallback_exc
                    raise

            extra = dict(backend_result.extra)
            extra.update(
                {
                    "fallback_used": fallback_used,
                    "primary_failures": len(failures),
                    "audio_profile": request.audio_profile,
                    "transcription_profile": profile.name,
                    "enhance_audio": request.enhance_audio,
                    "converted": prepared.converted,
                }
            )
            metrics = TranscriptionMetrics.create(
                backend=backend_result.backend,
                model=backend_result.model,
                threads=backend_result.threads,
                audio_duration_sec=prepared.duration_sec,
                preprocess_sec=prepared.preprocess_sec,
                inference_sec=backend_result.inference_sec,
                cold_start_sec=backend_result.cold_start_sec,
                cold_start=backend_result.cold_start,
                extra=extra,
            )
            result = TranscriptionResult(
                text=backend_result.text,
                segments=backend_result.segments,
                duration=prepared.duration_sec,
                metrics=metrics,
            )
            with self._lock:
                self._last_metrics = metrics
            return result

    def status(self) -> dict[str, Any]:
        with self._lock:
            last_job = self._last_metrics.to_dict() if self._last_metrics else None
        primary_status = None
        if self._primary is not None:
            status = getattr(self._primary, "status", None)
            if callable(status):
                primary_status = status()
        return {"primary": primary_status, "last_job": last_job}

    def shutdown(self) -> None:
        if self._primary is None:
            return
        close = getattr(self._primary, "shutdown", None)
        if callable(close):
            close()
            return
        reset = getattr(self._primary, "reset", None)
        if callable(reset):
            reset()
