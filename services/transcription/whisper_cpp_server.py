"""HTTP client backend for a persistent whisper.cpp server."""

from __future__ import annotations

import time
import threading
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx

from services.transcription.profiles import TranscriptionProfile, get_profile
from services.transcription.server_manager import ServerLaunchSpec, WhisperServerManager
from services.transcription.types import BackendTranscription, TranscriptionRequest


class InferenceClient(Protocol):
    def infer(
        self,
        url: str,
        wav_path: Path,
        fields: dict[str, str],
        timeout_sec: float,
    ) -> dict[str, object]:
        ...


class HttpxInferenceClient:
    def infer(
        self,
        url: str,
        wav_path: Path,
        fields: dict[str, str],
        timeout_sec: float,
    ) -> dict[str, object]:
        with wav_path.open("rb") as audio_file:
            response = httpx.post(
                url,
                files={"file": (wav_path.name, audio_file, "audio/wav")},
                data=fields,
                timeout=timeout_sec,
            )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("whisper-server returned a non-object JSON response")
        return payload


class WhisperCppServerTranscriber:
    def __init__(
        self,
        *,
        backend: str,
        manager: WhisperServerManager,
        executable: Path,
        models: dict[str, Path],
        vad_model: Path | None,
        threads: int,
        flash_attn: bool,
        client: InferenceClient | None = None,
        clock: Callable[[], float] = time.perf_counter,
        request_timeout_sec: float = 3600.0,
    ) -> None:
        self.backend = backend
        self.manager = manager
        self.executable = executable.expanduser().resolve()
        self.models = {key: value.expanduser().resolve() for key, value in models.items()}
        self.vad_model = vad_model.expanduser().resolve() if vad_model else None
        self.threads = max(1, int(threads))
        self.flash_attn = bool(flash_attn)
        self._client = client or HttpxInferenceClient()
        self._clock = clock
        self._request_timeout_sec = request_timeout_sec
        self._request_lock = threading.RLock()

    def reset(self) -> None:
        with self._request_lock:
            self.manager.stop()

    def warm(self, profile_name: str) -> None:
        profile = get_profile(profile_name)
        with self._request_lock:
            self.manager.ensure_running(self._launch_spec(profile))

    def shutdown(self) -> None:
        with self._request_lock:
            self.manager.stop()

    def status(self) -> dict[str, Any]:
        return self.manager.status()

    def transcribe_wav(
        self,
        wav_path: Path,
        request: TranscriptionRequest,
        profile: TranscriptionProfile,
    ) -> BackendTranscription:
        with self._request_lock:
            wav = wav_path.expanduser().resolve()
            model = self.models.get(profile.model_key)
            if model is None:
                raise RuntimeError(f"no whisper model configured for profile {profile.name}")
            spec = self._launch_spec(profile)
            startup_started_at = self._clock()
            cold_start = self.manager.ensure_running(spec)
            ready_at = self._clock()
            cold_start_sec = (
                max(0.0, ready_at - startup_started_at) if cold_start else 0.0
            )
            fields = {
                "language": request.language or "auto",
                "prompt": request.initial_prompt,
                "response_format": "verbose_json",
                "token_timestamps": "false",
                "no_language_probabilities": "true",
                "max_context": "0",
                "beam_size": str(profile.beam_size),
                "best_of": str(profile.best_of),
                "vad": "true" if self.vad_model else "false",
                "vad_threshold": "0.4",
                "vad_min_speech_duration_ms": "200",
                "vad_min_silence_duration_ms": "300",
                "vad_speech_pad_ms": "100",
            }
            payload = self._client.infer(
                self.manager.inference_url,
                wav,
                fields,
                self._request_timeout_sec,
            )
            inference_sec = max(0.0, self._clock() - ready_at)
            segments, text = _parse_verbose_json(payload)
            return BackendTranscription(
                text=text,
                segments=segments,
                backend=self.backend,
                model=model.name,
                threads=self.threads,
                inference_sec=inference_sec,
                cold_start=cold_start,
                cold_start_sec=cold_start_sec,
                extra={"flash_attn": self.flash_attn, "transport": "server"},
            )

    def _launch_spec(self, profile: TranscriptionProfile) -> ServerLaunchSpec:
        model = self.models.get(profile.model_key)
        if model is None:
            raise RuntimeError(f"no whisper model configured for profile {profile.name}")
        return ServerLaunchSpec(
            backend=self.backend,
            executable=self.executable,
            model=model,
            vad_model=self.vad_model,
            threads=self.threads,
            flash_attn=self.flash_attn,
            profile=profile,
        )


def _parse_verbose_json(payload: dict[str, object]) -> tuple[list[dict[str, Any]], str]:
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise RuntimeError("whisper-server JSON is missing segments")
    segments: list[dict[str, Any]] = []
    parts: list[str] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        try:
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or 0.0)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("whisper-server returned invalid segment timestamps") from exc
        segments.append({"start": start, "end": end, "text": text})
        if text:
            parts.append(text)
    return segments, " ".join(parts).strip()
