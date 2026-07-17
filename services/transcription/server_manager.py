"""Lifecycle management for a localhost-only persistent whisper-server."""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from services.transcription.profiles import TranscriptionProfile


@dataclass(frozen=True)
class ServerLaunchSpec:
    backend: str
    executable: Path
    model: Path
    vad_model: Path | None
    threads: int
    flash_attn: bool
    profile: TranscriptionProfile

    def signature(self) -> tuple[Any, ...]:
        return (
            self.backend,
            str(self.executable.expanduser().resolve()),
            str(self.model.expanduser().resolve()),
            str(self.vad_model.expanduser().resolve()) if self.vad_model else None,
            max(1, int(self.threads)),
            bool(self.flash_attn),
            self.profile.name,
            self.profile.beam_size,
            self.profile.best_of,
            self.profile.no_fallback,
        )


def _default_health_check(url: str) -> bool:
    try:
        response = httpx.get(url, timeout=1.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


class WhisperServerManager:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        start_timeout_sec: float,
        stop_timeout_sec: float,
        log_path: Path,
        popen: Callable[..., Any] = subprocess.Popen,
        health_check: Callable[[str], bool] = _default_health_check,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("whisper-server must bind to 127.0.0.1")
        self.host = host
        self.port = int(port)
        self.start_timeout_sec = max(0.1, float(start_timeout_sec))
        self.stop_timeout_sec = max(0.1, float(stop_timeout_sec))
        self.log_path = log_path.expanduser().resolve()
        self._popen = popen
        self._health_check = health_check
        self._sleeper = sleeper
        self._clock = clock
        self._process: Any | None = None
        self._log_handle: Any | None = None
        self._active_spec: ServerLaunchSpec | None = None
        self._state = "stopped"
        self._last_error: str | None = None
        self._lock = threading.RLock()

    @property
    def inference_url(self) -> str:
        return f"http://{self.host}:{self.port}/inference"

    def ensure_running(self, spec: ServerLaunchSpec) -> bool:
        with self._lock:
            if self._is_running() and self._active_spec is not None:
                if self._active_spec.signature() == spec.signature():
                    return False
                self.stop()
            elif self._process is not None:
                self.stop()
            self.start(spec)
            return True

    def start(self, spec: ServerLaunchSpec) -> None:
        with self._lock:
            executable = spec.executable.expanduser().resolve()
            model = spec.model.expanduser().resolve()
            vad_model = spec.vad_model.expanduser().resolve() if spec.vad_model else None
            if not executable.exists():
                raise RuntimeError(f"whisper-server missing: {executable}")
            if not model.exists():
                raise RuntimeError(f"whisper model missing: {model}")
            if vad_model and not vad_model.exists():
                raise RuntimeError(f"Whisper VAD model missing: {vad_model}")

            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_log()
            self._log_handle = self.log_path.open("a", encoding="utf-8")
            command = self._build_command(spec, executable, model, vad_model)
            self._state = "starting"
            self._last_error = None
            try:
                self._process = self._popen(
                    command,
                    stdout=self._log_handle,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    shell=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self._wait_ready()
            except Exception as exc:
                self._state = "failed"
                self._last_error = str(exc)
                self._terminate_process()
                self._close_log()
                raise
            self._active_spec = spec
            self._state = "ready"

    def restart(self) -> None:
        with self._lock:
            if self._active_spec is None:
                raise RuntimeError("whisper-server has no launch configuration")
            spec = self._active_spec
            self.stop()
            self.start(spec)

    def stop(self) -> None:
        with self._lock:
            self._state = "stopping"
            self._terminate_process()
            self._process = None
            self._active_spec = None
            self._close_log()
            self._state = "stopped"

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._is_running()
            spec = self._active_spec
            return {
                "state": self._state,
                "server_running": running,
                "pid": getattr(self._process, "pid", None) if running else None,
                "backend": spec.backend if spec else None,
                "profile": spec.profile.name if spec else None,
                "model": spec.model.name if spec else None,
                "threads": spec.threads if spec else None,
                "flash_attn": spec.flash_attn if spec else None,
                "last_error": self._last_error,
            }

    def _is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _wait_ready(self) -> None:
        deadline = self._clock() + self.start_timeout_sec
        health_url = f"http://{self.host}:{self.port}/health"
        while self._clock() <= deadline:
            if self._process is None or self._process.poll() is not None:
                returncode = None if self._process is None else self._process.poll()
                raise RuntimeError(f"whisper-server exited before ready (rc={returncode})")
            if self._health_check(health_url):
                return
            self._sleeper(0.1)
        raise TimeoutError(
            f"whisper-server was not ready within {self.start_timeout_sec:.1f}s"
        )

    def _terminate_process(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=self.stop_timeout_sec)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=self.stop_timeout_sec)

    def _build_command(
        self,
        spec: ServerLaunchSpec,
        executable: Path,
        model: Path,
        vad_model: Path | None,
    ) -> list[str]:
        command = [
            str(executable),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--model",
            str(model),
            "--language",
            "ko",
            "--threads",
            str(max(1, int(spec.threads))),
            "--processors",
            "1",
            "--max-context",
            "0",
            "--beam-size",
            str(spec.profile.beam_size),
            "--best-of",
            str(spec.profile.best_of),
            "--flash-attn" if spec.flash_attn else "--no-flash-attn",
        ]
        if spec.profile.no_fallback:
            command.append("--no-fallback")
        if vad_model:
            command.extend(
                [
                    "--vad",
                    "--vad-model",
                    str(vad_model),
                    "--vad-threshold",
                    "0.4",
                    "--vad-min-speech-duration-ms",
                    "200",
                    "--vad-min-silence-duration-ms",
                    "300",
                    "--vad-speech-pad-ms",
                    "100",
                ]
            )
        return command

    def _rotate_log(self) -> None:
        if not self.log_path.exists() or self.log_path.stat().st_size < 5 * 1024 * 1024:
            return
        oldest = self.log_path.with_suffix(f"{self.log_path.suffix}.3")
        oldest.unlink(missing_ok=True)
        for index in (2, 1):
            source = self.log_path.with_suffix(f"{self.log_path.suffix}.{index}")
            if source.exists():
                source.replace(self.log_path.with_suffix(f"{self.log_path.suffix}.{index + 1}"))
        self.log_path.replace(self.log_path.with_suffix(f"{self.log_path.suffix}.1"))

    def _close_log(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
