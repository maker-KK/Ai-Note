"""Environment-backed transcription configuration without import-time globals."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from services.transcription.profiles import get_profile


_BACKENDS = {
    "auto",
    "whisper_cpp_vulkan",
    "whisper_cpp_cpu",
    "whisper_cpp_cli",
}


def _bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _relative_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (project_root / path).resolve() if not path.is_absolute() else path.resolve()


def _parse_threads(raw: str) -> int | str:
    normalized = (raw or "auto").strip().lower()
    if normalized == "auto":
        return "auto"
    try:
        value = int(normalized)
    except ValueError as exc:
        raise ValueError("WHISPER_THREADS must be 'auto' or a positive integer") from exc
    if value < 1:
        raise ValueError("WHISPER_THREADS must be 'auto' or a positive integer")
    return value


@dataclass(frozen=True)
class TranscriptionConfig:
    backend: str
    default_profile: str
    max_concurrency: int
    cpu_cli: Path
    cpu_server: Path
    vulkan_cli: Path
    vulkan_server: Path
    baseline_cli: Path
    baseline_threads: int
    balanced_model: Path
    quality_model: Path
    vad_model: Path
    threads: int | str
    processors: int
    flash_attn: str
    server_host: str
    server_port: int
    server_start_timeout_sec: float
    server_stop_timeout_sec: float
    request_timeout_sec: float
    ffmpeg_exe: Path
    ffprobe_exe: Path
    temp_dir: Path
    enhance_default: bool
    save_raw_json: bool
    raw_json_dir: Path
    benchmark_cache: Path
    benchmark_dir: Path
    min_similarity: float
    max_glossary_recall_drop: float
    server_log: Path
    whisper_commit: str

    @classmethod
    def from_env(
        cls,
        project_root: Path,
        *,
        env: Mapping[str, str] | None = None,
    ) -> "TranscriptionConfig":
        values = os.environ if env is None else env
        root = project_root.expanduser().resolve()
        local_app_data = _path(
            values.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
        )
        ai_note_root = local_app_data / "AiNote"
        default_whisper_root = ai_note_root / "whisper.cpp"

        legacy_cli_raw = (values.get("WHISPER_CLI") or "").strip()
        legacy_model_raw = (values.get("WHISPER_MODEL") or "").strip()
        legacy_vad_raw = (values.get("WHISPER_VAD_MODEL") or "").strip()
        legacy_cli = _path(legacy_cli_raw) if legacy_cli_raw else None
        legacy_model = _path(legacy_model_raw) if legacy_model_raw else None

        if legacy_cli and len(legacy_cli.parents) >= 4:
            inferred_whisper_root = legacy_cli.parents[3]
        else:
            inferred_whisper_root = default_whisper_root

        cpu_cli = _path(
            values.get("WHISPER_CPP_CPU_CLI")
            or inferred_whisper_root / "build-cpu" / "bin" / "Release" / "whisper-cli.exe"
        )
        cpu_server = _path(
            values.get("WHISPER_CPP_CPU_SERVER") or cpu_cli.with_name("whisper-server.exe")
        )
        vulkan_cli = _path(
            values.get("WHISPER_CPP_VULKAN_CLI")
            or legacy_cli
            or default_whisper_root / "build-vulkan" / "bin" / "Release" / "whisper-cli.exe"
        )
        vulkan_server = _path(
            values.get("WHISPER_CPP_VULKAN_SERVER")
            or vulkan_cli.with_name("whisper-server.exe")
        )
        baseline_cli = _path(
            values.get("TRANSCRIPTION_BASELINE_CLI")
            or legacy_cli
            or cpu_cli
        )
        baseline_threads = int(values.get("TRANSCRIPTION_BASELINE_THREADS") or "8")
        if baseline_threads < 1:
            raise ValueError("TRANSCRIPTION_BASELINE_THREADS must be at least 1")

        model_root = legacy_model.parent if legacy_model else ai_note_root / "models"
        balanced_model = _path(
            values.get("WHISPER_MODEL_BALANCED")
            or legacy_model
            or model_root / "ggml-large-v3-turbo-q5_0.bin"
        )
        quality_model = _path(
            values.get("WHISPER_MODEL_QUALITY")
            or legacy_model
            or model_root / "ggml-large-v3.bin"
        )
        vad_model = _path(
            values.get("WHISPER_VAD_MODEL")
            or legacy_vad_raw
            or model_root / "ggml-silero-v6.2.0.bin"
        )

        backend = (values.get("TRANSCRIBER_BACKEND") or "auto").strip().lower()
        if backend not in _BACKENDS:
            raise ValueError(f"unsupported TRANSCRIBER_BACKEND: {backend}")
        default_profile = (values.get("TRANSCRIPTION_PROFILE") or "balanced").strip().lower()
        get_profile(default_profile)
        max_concurrency = int(values.get("TRANSCRIPTION_MAX_CONCURRENCY") or "1")
        if max_concurrency < 1:
            raise ValueError("TRANSCRIPTION_MAX_CONCURRENCY must be at least 1")
        processors = int(values.get("WHISPER_PROCESSORS") or "1")
        if processors != 1:
            raise ValueError("WHISPER_PROCESSORS must be 1 for the managed runtime")
        flash_attn = (values.get("WHISPER_FLASH_ATTN") or "auto").strip().lower()
        if flash_attn not in {"auto", "on", "off"}:
            raise ValueError("WHISPER_FLASH_ATTN must be auto, on, or off")
        server_host = (values.get("WHISPER_SERVER_HOST") or "127.0.0.1").strip()
        if server_host != "127.0.0.1":
            raise ValueError("WHISPER_SERVER_HOST must be 127.0.0.1")

        temp_dir = _relative_path(
            root,
            values.get("TRANSCRIPTION_TEMP_DIR") or ai_note_root / "temp",
        )
        benchmark_cache = _relative_path(
            root,
            values.get("TRANSCRIPTION_BENCHMARK_CACHE")
            or Path("logs") / "transcription_backend_cache.json",
        )
        benchmark_dir = _relative_path(
            root,
            values.get("TRANSCRIPTION_BENCHMARK_DIR")
            or Path("logs") / "transcription_benchmarks",
        )
        raw_json_dir = _relative_path(
            root,
            values.get("WHISPER_RAW_JSON_DIR")
            or Path("logs") / "whisper_output",
        )
        server_log = _relative_path(
            root,
            values.get("WHISPER_SERVER_LOG")
            or Path("logs") / "whisper-server.log",
        )

        return cls(
            backend=backend,
            default_profile=default_profile,
            max_concurrency=max_concurrency,
            cpu_cli=cpu_cli,
            cpu_server=cpu_server,
            vulkan_cli=vulkan_cli,
            vulkan_server=vulkan_server,
            baseline_cli=baseline_cli,
            baseline_threads=baseline_threads,
            balanced_model=balanced_model,
            quality_model=quality_model,
            vad_model=vad_model,
            threads=_parse_threads(values.get("WHISPER_THREADS") or "auto"),
            processors=processors,
            flash_attn=flash_attn,
            server_host=server_host,
            server_port=int(values.get("WHISPER_SERVER_PORT") or "8766"),
            server_start_timeout_sec=float(
                values.get("WHISPER_SERVER_START_TIMEOUT") or "30"
            ),
            server_stop_timeout_sec=float(
                values.get("WHISPER_SERVER_STOP_TIMEOUT") or "10"
            ),
            request_timeout_sec=float(
                values.get("WHISPER_REQUEST_TIMEOUT") or "3600"
            ),
            ffmpeg_exe=Path(values.get("FFMPEG_EXE") or "ffmpeg"),
            ffprobe_exe=Path(values.get("FFPROBE_EXE") or "ffprobe"),
            temp_dir=temp_dir,
            enhance_default=_bool(values, "AUDIO_ENHANCE_DEFAULT", False),
            save_raw_json=_bool(values, "WHISPER_SAVE_RAW_JSON", False),
            raw_json_dir=raw_json_dir,
            benchmark_cache=benchmark_cache,
            benchmark_dir=benchmark_dir,
            min_similarity=float(values.get("TRANSCRIPTION_MIN_SIMILARITY") or "0.88"),
            max_glossary_recall_drop=float(
                values.get("TRANSCRIPTION_MAX_GLOSSARY_RECALL_DROP") or "0.05"
            ),
            server_log=server_log,
            whisper_commit=(
                values.get("WHISPER_CPP_COMMIT")
                or "fc674574ca27cac59a15e5b22a09b9d9ad62aafe"
            ).strip(),
        )
