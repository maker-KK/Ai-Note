"""Resolved transcription runtime and application lifespan integration."""

from __future__ import annotations

import logging
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from services.transcription.auto import AutoTranscriber, choose_backend
from services.transcription.benchmark import BenchmarkCache
from services.transcription.config import TranscriptionConfig
from services.transcription.hardware import (
    HardwareInfo,
    detect_hardware,
    file_sha256,
    hardware_fingerprint,
    thread_candidates,
)
from services.transcription.preprocess import AudioPreprocessor
from services.transcription.server_manager import WhisperServerManager
from services.transcription.types import TranscriptionRequest, TranscriptionResult
from services.transcription.whisper_cpp_cli import WhisperCppCliTranscriber
from services.transcription.whisper_cpp_server import WhisperCppServerTranscriber


logger = logging.getLogger("whisper-recorder.transcription.runtime")


@dataclass(frozen=True)
class RuntimeSelection:
    backend: str
    threads: int
    flash_attn: bool
    balanced_model: Path
    quality_model: Path
    benchmark_cached: bool
    selected_rtf: float | None
    benchmark_measured_at: str | None


def resolve_runtime_selection(
    config: TranscriptionConfig,
    hardware: HardwareInfo,
    cache_payload: dict[str, Any] | None,
    *,
    available_backends: Iterable[str],
) -> RuntimeSelection:
    available = set(available_backends)
    backend = choose_backend(config.backend, available, cache_payload)
    selected = cache_payload.get("selected") if cache_payload else None
    valid_selected = (
        isinstance(selected, dict)
        and selected.get("backend") == backend
        and selected.get("quality_pass") is True
    )

    if isinstance(config.threads, int):
        threads = config.threads
    elif valid_selected and isinstance(selected.get("threads"), int):
        threads = max(1, int(selected["threads"]))
    elif backend == "whisper_cpp_vulkan":
        threads = max(1, hardware.logical_cores)
    else:
        threads = thread_candidates(
            hardware.physical_cores,
            hardware.logical_cores,
        )[-1]

    if config.flash_attn == "on":
        flash_attn = True
    elif config.flash_attn == "off":
        flash_attn = False
    elif valid_selected and isinstance(selected.get("flash_attn"), bool):
        flash_attn = bool(selected["flash_attn"])
    else:
        flash_attn = backend == "whisper_cpp_vulkan"

    balanced_model = config.balanced_model
    if valid_selected:
        selected_model = str(selected.get("model") or "")
        if selected_model == config.quality_model.name:
            balanced_model = config.quality_model
        elif selected_model == config.balanced_model.name:
            balanced_model = config.balanced_model

    selected_rtf = None
    if valid_selected and isinstance(selected.get("median_warm_rtf"), (int, float)):
        selected_rtf = float(selected["median_warm_rtf"])
    measured_at = None
    if cache_payload and isinstance(cache_payload.get("measured_at"), str):
        measured_at = str(cache_payload["measured_at"])

    return RuntimeSelection(
        backend=backend,
        threads=threads,
        flash_attn=flash_attn,
        balanced_model=balanced_model,
        quality_model=config.quality_model,
        benchmark_cached=bool(valid_selected),
        selected_rtf=selected_rtf,
        benchmark_measured_at=measured_at,
    )


class TranscriptionRuntime:
    def __init__(
        self,
        *,
        config: TranscriptionConfig,
        hardware: HardwareInfo,
        selection: RuntimeSelection,
        auto_transcriber: AutoTranscriber,
        primary: Any | None,
        fingerprint: str,
    ) -> None:
        self.config = config
        self.hardware = hardware
        self.selection = selection
        self.auto_transcriber = auto_transcriber
        self.primary = primary
        self._fingerprint = fingerprint
        self._startup_error: str | None = None

    def start(self) -> None:
        if self.primary is None:
            return
        try:
            self.primary.warm(self.config.default_profile)
        except Exception as exc:  # noqa: BLE001
            self._startup_error = str(exc)
            logger.warning("whisper-server warmup failed; CLI fallback remains available: %s", exc)

    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResult:
        return self.auto_transcriber.transcribe(request)

    def shutdown(self) -> None:
        self.auto_transcriber.shutdown()

    def status(self) -> dict[str, Any]:
        auto_status = self.auto_transcriber.status()
        server_status = (
            self.primary.status()
            if self.primary is not None and callable(getattr(self.primary, "status", None))
            else {
                "state": "degraded" if self._startup_error else "not_configured",
                "server_running": False,
                "last_error": self._startup_error,
            }
        )
        if self._startup_error and isinstance(server_status, dict):
            server_status = dict(server_status)
            server_status["last_error"] = self._startup_error
            if not server_status.get("server_running"):
                server_status["state"] = "degraded"
        return {
            "backend": self.selection.backend,
            "profile": self.config.default_profile,
            "model": self.selection.balanced_model.name,
            "threads": self.selection.threads,
            "flash_attn": self.selection.flash_attn,
            "server_running": bool(server_status.get("server_running")),
            "server": server_status,
            "hardware": self.hardware.to_dict(),
            "benchmark": {
                "cached": self.selection.benchmark_cached,
                "selected_rtf": self.selection.selected_rtf,
                "measured_at": self.selection.benchmark_measured_at,
            },
            "executables": {
                "cpu_cli": self.config.cpu_cli.exists(),
                "cpu_server": self.config.cpu_server.exists(),
                "vulkan_cli": self.config.vulkan_cli.exists(),
                "vulkan_server": self.config.vulkan_server.exists(),
            },
            "last_job": auto_status.get("last_job"),
        }


def compute_runtime_fingerprint(
    config: TranscriptionConfig,
    hardware: HardwareInfo,
) -> str:
    artifact_entries: list[dict[str, Any]] = []
    for model in (config.balanced_model, config.quality_model, config.vad_model):
        if model.exists():
            artifact_entries.append(
                {
                    "kind": "model",
                    "name": model.name,
                    "size": model.stat().st_size,
                    "sha256": file_sha256(model),
                }
            )
        else:
            artifact_entries.append(
                {"kind": "model", "name": model.name, "missing": True}
            )
    for executable in (
        config.cpu_cli,
        config.cpu_server,
        config.vulkan_cli,
        config.vulkan_server,
    ):
        if executable.exists():
            artifact_entries.append(
                {
                    "kind": "executable",
                    "name": executable.name,
                    "size": executable.stat().st_size,
                    "sha256": file_sha256(executable),
                }
            )
        else:
            artifact_entries.append(
                {"kind": "executable", "name": executable.name, "missing": True}
            )
    if config.baseline_cli.exists():
        artifact_entries.append(
            {
                "kind": "baseline_executable",
                "name": config.baseline_cli.name,
                "size": config.baseline_cli.stat().st_size,
                "sha256": file_sha256(config.baseline_cli),
                "threads": config.baseline_threads,
            }
        )
    else:
        artifact_entries.append(
            {
                "kind": "baseline_executable",
                "name": config.baseline_cli.name,
                "missing": True,
                "threads": config.baseline_threads,
            }
        )
    artifact_entries.append(
        {
            "kind": "quality_gate",
            "version": 1,
            "min_similarity": config.min_similarity,
            "max_glossary_recall_drop": config.max_glossary_recall_drop,
        }
    )
    encoded = json.dumps(artifact_entries, sort_keys=True, separators=(",", ":"))
    combined_model_sha = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return hardware_fingerprint(
        hardware,
        whisper_commit=config.whisper_commit,
        model_sha256=combined_model_sha,
        backend_build="managed-cpu-vulkan",
    )


def build_runtime(
    config: TranscriptionConfig,
    *,
    hardware: HardwareInfo | None = None,
) -> TranscriptionRuntime:
    detected_hardware = hardware or detect_hardware()
    fingerprint = compute_runtime_fingerprint(config, detected_hardware)
    cache_payload = BenchmarkCache(config.benchmark_cache).load(fingerprint)

    has_model = config.balanced_model.exists() or config.quality_model.exists()
    cpu_cli_executable = config.cpu_cli if config.cpu_cli.exists() else config.vulkan_cli
    available: set[str] = set()
    if cpu_cli_executable.exists() and has_model:
        available.add("whisper_cpp_cpu")
        available.add("whisper_cpp_cli")
    if config.vulkan_server.exists() and has_model:
        available.add("whisper_cpp_vulkan")
    if not available:
        raise RuntimeError("no usable whisper.cpp executable and model combination was found")

    selection = resolve_runtime_selection(
        config,
        detected_hardware,
        cache_payload,
        available_backends=available,
    )
    models = {
        "balanced": selection.balanced_model,
        "quality": selection.quality_model,
    }
    vad_model = config.vad_model if config.vad_model.exists() else None
    preprocessor = AudioPreprocessor(
        ffmpeg_exe=config.ffmpeg_exe,
        ffprobe_exe=config.ffprobe_exe,
        temp_root=config.temp_dir,
    )

    cpu_fallback = cache_payload.get("cpu_fallback") if cache_payload else None
    if isinstance(config.threads, int):
        cpu_threads = config.threads
    elif isinstance(cpu_fallback, dict) and isinstance(cpu_fallback.get("threads"), int):
        cpu_threads = max(1, int(cpu_fallback["threads"]))
    else:
        cpu_threads = thread_candidates(
            detected_hardware.physical_cores,
            detected_hardware.logical_cores,
        )[-1]
    cpu_balanced_model = selection.balanced_model
    if isinstance(cpu_fallback, dict):
        fallback_model = str(cpu_fallback.get("model") or "")
        if fallback_model == config.quality_model.name:
            cpu_balanced_model = config.quality_model
        elif fallback_model == config.balanced_model.name:
            cpu_balanced_model = config.balanced_model
    cpu_models = {
        "balanced": cpu_balanced_model,
        "quality": config.quality_model,
    }
    cpu_cli = WhisperCppCliTranscriber(
        backend="whisper_cpp_cpu",
        executable=cpu_cli_executable,
        models=cpu_models,
        vad_model=vad_model,
        threads=cpu_threads,
        flash_attn=False,
        no_gpu=True,
        save_raw_json=config.save_raw_json,
        raw_json_dir=config.raw_json_dir,
        temp_root=config.temp_dir,
        timeout_sec=config.request_timeout_sec,
    )

    primary: WhisperCppServerTranscriber | None = None
    if selection.backend == "whisper_cpp_vulkan" and config.vulkan_server.exists():
        server_executable = config.vulkan_server
        backend_name = "whisper_cpp_vulkan"
    elif selection.backend == "whisper_cpp_cpu" and config.cpu_server.exists():
        server_executable = config.cpu_server
        backend_name = "whisper_cpp_cpu"
    else:
        server_executable = None
        backend_name = selection.backend

    if server_executable is not None:
        manager = WhisperServerManager(
            host=config.server_host,
            port=config.server_port,
            start_timeout_sec=config.server_start_timeout_sec,
            stop_timeout_sec=config.server_stop_timeout_sec,
            log_path=config.server_log,
        )
        primary = WhisperCppServerTranscriber(
            backend=backend_name,
            manager=manager,
            executable=server_executable,
            models=models,
            vad_model=vad_model,
            threads=selection.threads,
            flash_attn=selection.flash_attn,
            request_timeout_sec=config.request_timeout_sec,
        )

    auto = AutoTranscriber(
        preprocessor=preprocessor,
        primary=primary,
        cpu_cli=cpu_cli,
    )
    return TranscriptionRuntime(
        config=config,
        hardware=detected_hardware,
        selection=selection,
        auto_transcriber=auto,
        primary=primary,
        fingerprint=fingerprint,
    )
