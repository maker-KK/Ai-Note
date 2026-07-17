"""Backward-compatible facade for the managed transcription runtime."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from services.transcription.config import TranscriptionConfig
from services.transcription.runtime import TranscriptionRuntime, build_runtime
from services.transcription.types import TranscriptionRequest


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_APP_DATA = Path(
    os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
)
_DEFAULT_WHISPER_ROOT = _LOCAL_APP_DATA / "AiNote" / "whisper.cpp"

# Legacy aliases remain available for /health and older imports. Runtime logic
# reads TranscriptionConfig instead of freezing these values at import time.
WHISPER_CLI = Path(
    os.environ.get(
        "WHISPER_CLI",
        str(_DEFAULT_WHISPER_ROOT / "build-vulkan" / "bin" / "Release" / "whisper-cli.exe"),
    )
)
WHISPER_MODEL = Path(
    os.environ.get(
        "WHISPER_MODEL",
        str(_LOCAL_APP_DATA / "AiNote" / "models" / "ggml-large-v3.bin"),
    )
)
WHISPER_VAD_MODEL = Path(
    os.environ.get(
        "WHISPER_VAD_MODEL",
        str(_LOCAL_APP_DATA / "AiNote" / "models" / "ggml-silero-v6.2.0.bin"),
    )
)
_threads_raw = os.environ.get("WHISPER_THREADS", "auto").strip().lower()
WHISPER_THREADS: int | str = int(_threads_raw) if _threads_raw.isdigit() else "auto"

_config: TranscriptionConfig | None = None
_runtime: Any | None = None
_runtime_lock = threading.RLock()


def configure(config: TranscriptionConfig) -> None:
    global _config
    with _runtime_lock:
        _config = config


def configure_runtime(runtime: Any | None) -> None:
    """Install an already-built runtime, primarily for dependency injection."""
    global _runtime
    with _runtime_lock:
        _runtime = runtime


def _ensure_runtime() -> TranscriptionRuntime:
    global _config, _runtime
    with _runtime_lock:
        if _runtime is None:
            if _config is None:
                _config = TranscriptionConfig.from_env(_PROJECT_ROOT)
            _runtime = build_runtime(_config)
        return _runtime


def start() -> None:
    _ensure_runtime().start()


def shutdown() -> None:
    with _runtime_lock:
        runtime = _runtime
    if runtime is not None:
        runtime.shutdown()


def reload() -> None:
    """Rebuild the runtime so a newly measured cache selection takes effect."""
    global _config, _runtime
    with _runtime_lock:
        if _config is None:
            _config = TranscriptionConfig.from_env(_PROJECT_ROOT)
        replacement = build_runtime(_config)
        previous = _runtime
        if previous is not None:
            previous.shutdown()
        try:
            replacement.start()
        except Exception:
            if previous is not None:
                previous.start()
            raise
        _runtime = replacement


def status() -> dict[str, Any]:
    with _runtime_lock:
        runtime = _runtime
    if runtime is None:
        return {
            "backend": None,
            "profile": (_config.default_profile if _config else "balanced"),
            "server_running": False,
            "server": {"state": "not_initialized", "server_running": False},
            "benchmark": {
                "cached": False,
                "selected_rtf": None,
                "measured_at": None,
            },
            "executables": {},
            "last_job": None,
        }
    return runtime.status()


def transcribe(
    audio_path: str | Path,
    language: str = "ko",
    initial_prompt: str = "",
    *,
    audio_profile: str = "upload",
    transcription_profile: str = "balanced",
    enhance_audio: bool = False,
) -> dict[str, Any]:
    source = Path(audio_path).expanduser().resolve()
    request = TranscriptionRequest(
        audio_path=source,
        language=language,
        initial_prompt=initial_prompt,
        audio_profile=audio_profile,
        transcription_profile=transcription_profile,
        enhance_audio=enhance_audio,
    )
    return _ensure_runtime().transcribe(request).to_dict()
