"""Construct and execute the mandatory whisper.cpp benchmark matrix."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import socket
from typing import Callable

from services.transcription.benchmark import (
    BenchmarkCache,
    BenchmarkCandidate,
    BenchmarkRunner,
)
from services.transcription.config import TranscriptionConfig
from services.transcription.hardware import HardwareInfo, detect_hardware, thread_candidates
from services.transcription.preprocess import AudioPreprocessor
from services.transcription.profiles import get_profile
from services.transcription.server_manager import WhisperServerManager
from services.transcription.types import (
    TranscriptionMetrics,
    TranscriptionRequest,
    TranscriptionResult,
)
from services.transcription.whisper_cpp_cli import WhisperCppCliTranscriber
from services.transcription.whisper_cpp_server import WhisperCppServerTranscriber


class _BenchmarkInvocation:
    def __init__(
        self,
        *,
        preprocessor: AudioPreprocessor,
        backend: object,
        profile_name: str,
        language: str = "ko",
        enhance_audio: bool = False,
        legacy_full_filters: bool = False,
    ) -> None:
        self._preprocessor = preprocessor
        self._backend = backend
        self._profile_name = profile_name
        self._language = language
        self._enhance_audio = enhance_audio
        self._legacy_full_filters = legacy_full_filters

    def __call__(self, audio_path: Path, glossary: str) -> TranscriptionResult:
        profile = get_profile(self._profile_name)
        request = TranscriptionRequest(
            audio_path=audio_path,
            language=self._language,
            initial_prompt=glossary,
            audio_profile="benchmark",
            transcription_profile=profile.name,
            enhance_audio=self._enhance_audio,
        )
        with self._preprocessor.prepare(
            audio_path,
            enhance_audio=self._enhance_audio,
            legacy_full_filters=self._legacy_full_filters,
        ) as prepared:
            transcribe_wav = getattr(self._backend, "transcribe_wav")
            backend_result = transcribe_wav(prepared.path, request, profile)
            metrics = TranscriptionMetrics.create(
                backend=backend_result.backend,
                model=backend_result.model,
                threads=backend_result.threads,
                audio_duration_sec=prepared.duration_sec,
                preprocess_sec=prepared.preprocess_sec,
                inference_sec=backend_result.inference_sec,
                cold_start_sec=backend_result.cold_start_sec,
                cold_start=backend_result.cold_start,
                extra={
                    **backend_result.extra,
                    "benchmark": True,
                    "legacy_full_filters": self._legacy_full_filters,
                },
            )
            return TranscriptionResult(
                text=backend_result.text,
                segments=backend_result.segments,
                duration=prepared.duration_sec,
                metrics=metrics,
            )

    def close(self) -> None:
        shutdown = getattr(self._backend, "shutdown", None)
        if callable(shutdown):
            shutdown()


@dataclass
class BenchmarkPlan:
    baseline: Callable[[Path, str], TranscriptionResult]
    baseline_model: str
    candidates: list[BenchmarkCandidate]
    _baseline_close: Callable[[], None]

    def close(self) -> None:
        for candidate in self.candidates:
            if candidate.close is not None:
                with suppress(Exception):
                    candidate.close()
        with suppress(Exception):
            self._baseline_close()


def _preprocessor(config: TranscriptionConfig) -> AudioPreprocessor:
    return AudioPreprocessor(
        ffmpeg_exe=config.ffmpeg_exe,
        ffprobe_exe=config.ffprobe_exe,
        temp_root=config.temp_dir,
    )


def _candidate_log_path(config: TranscriptionConfig, name: str) -> Path:
    safe_name = "".join(character if character.isalnum() else "-" for character in name)
    return config.server_log.with_name(
        f"{config.server_log.stem}-{safe_name}{config.server_log.suffix}"
    )


def _server_candidate(
    config: TranscriptionConfig,
    *,
    name: str,
    backend_name: str,
    executable: Path,
    threads: int,
    flash_attn: bool,
    language: str,
    port: int,
) -> BenchmarkCandidate:
    manager = WhisperServerManager(
        host=config.server_host,
        port=port,
        start_timeout_sec=config.server_start_timeout_sec,
        stop_timeout_sec=config.server_stop_timeout_sec,
        log_path=_candidate_log_path(config, name),
    )
    backend = WhisperCppServerTranscriber(
        backend=backend_name,
        manager=manager,
        executable=executable,
        models={
            "balanced": config.balanced_model,
            "quality": config.quality_model,
        },
        vad_model=config.vad_model if config.vad_model.exists() else None,
        threads=threads,
        flash_attn=flash_attn,
        request_timeout_sec=config.request_timeout_sec,
    )
    invocation = _BenchmarkInvocation(
        preprocessor=_preprocessor(config),
        backend=backend,
        profile_name="balanced",
        language=language,
    )
    return BenchmarkCandidate(
        name=name,
        backend=backend_name,
        profile="balanced",
        model=config.balanced_model.name,
        threads=threads,
        flash_attn=flash_attn,
        run=invocation,
        close=invocation.close,
    )


def _available_candidate_port(start: int, used: set[int]) -> int:
    first = min(65535, max(1024, int(start)))
    for port in range(first, 65536):
        if port in used:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
            try:
                candidate.bind(("127.0.0.1", port))
            except OSError:
                continue
        used.add(port)
        return port
    raise RuntimeError("no local port is available for transcription benchmark")


def build_benchmark_plan(
    config: TranscriptionConfig,
    hardware: HardwareInfo,
    *,
    language: str = "ko",
) -> BenchmarkPlan:
    """Build the mandatory matrix without starting any subprocesses."""
    if not config.quality_model.exists():
        raise RuntimeError(f"quality baseline model missing: {config.quality_model}")

    baseline_executable = config.baseline_cli
    if not baseline_executable.exists():
        raise RuntimeError("quality baseline requires a usable whisper-cli executable")
    baseline_is_cpu = baseline_executable == config.cpu_cli
    baseline_backend = WhisperCppCliTranscriber(
        backend="whisper_cpp_cpu" if baseline_is_cpu else "whisper_cpp_legacy_cli",
        executable=baseline_executable,
        models={
            "balanced": config.balanced_model,
            "quality": config.quality_model,
        },
        vad_model=config.vad_model if config.vad_model.exists() else None,
        threads=config.baseline_threads,
        flash_attn=None,
        no_gpu=baseline_is_cpu,
        temp_root=config.temp_dir,
        timeout_sec=config.request_timeout_sec,
    )
    baseline = _BenchmarkInvocation(
        preprocessor=_preprocessor(config),
        backend=baseline_backend,
        profile_name="quality",
        language=language,
        legacy_full_filters=True,
    )

    candidates: list[BenchmarkCandidate] = []
    used_ports = {config.server_port}
    next_port = config.server_port + 1
    if config.balanced_model.exists() and config.cpu_server.exists():
        for threads in thread_candidates(
            hardware.physical_cores,
            hardware.logical_cores,
        ):
            for flash_attn in (False, True):
                name = (
                    f"cpu-native-balanced-t{threads}-flash-"
                    f"{'on' if flash_attn else 'off'}"
                )
                candidates.append(
                    _server_candidate(
                        config,
                        name=name,
                        backend_name="whisper_cpp_cpu",
                        executable=config.cpu_server,
                        threads=threads,
                        flash_attn=flash_attn,
                        language=language,
                        port=_available_candidate_port(next_port, used_ports),
                    )
                )

    if config.balanced_model.exists() and config.vulkan_server.exists():
        for flash_attn in (False, True):
            name = f"vulkan-balanced-flash-{'on' if flash_attn else 'off'}"
            candidates.append(
                _server_candidate(
                    config,
                    name=name,
                    backend_name="whisper_cpp_vulkan",
                    executable=config.vulkan_server,
                    threads=max(1, hardware.logical_cores),
                    flash_attn=flash_attn,
                    language=language,
                    port=_available_candidate_port(next_port, used_ports),
                )
            )

    if not candidates:
        raise RuntimeError("no mandatory whisper.cpp benchmark candidate is available")

    return BenchmarkPlan(
        baseline=baseline,
        baseline_model=config.quality_model.name,
        candidates=candidates,
        _baseline_close=baseline.close,
    )


def run_configured_benchmark(
    *,
    config: TranscriptionConfig,
    audio_path: Path,
    glossary: str = "",
    runs: int = 2,
    language: str = "ko",
    hardware: HardwareInfo | None = None,
) -> dict[str, object]:
    """Run the quality-gated matrix and persist redacted reports and cache."""
    from services.transcription.runtime import compute_runtime_fingerprint

    detected_hardware = hardware or detect_hardware()
    fingerprint = compute_runtime_fingerprint(config, detected_hardware)
    plan = build_benchmark_plan(
        config,
        detected_hardware,
        language=language,
    )
    runner = BenchmarkRunner(
        output_dir=config.benchmark_dir,
        cache=BenchmarkCache(config.benchmark_cache),
        fingerprint=fingerprint,
        min_similarity=config.min_similarity,
        max_glossary_recall_drop=config.max_glossary_recall_drop,
    )
    try:
        return runner.run(
            audio_path=audio_path,
            glossary=glossary,
            baseline=plan.baseline,
            candidates=plan.candidates,
            runs=runs,
            on_ac_power=detected_hardware.on_ac_power,
        )
    finally:
        plan.close()
