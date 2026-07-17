"""Audio probing and lightweight FFmpeg command construction."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator


@dataclass(frozen=True)
class AudioProbe:
    duration_sec: float
    codec_name: str
    sample_rate: int
    channels: int
    format_name: str


@dataclass(frozen=True)
class PreparedAudio:
    path: Path
    duration_sec: float
    preprocess_sec: float
    converted: bool


ProcessRunner = Callable[..., subprocess.CompletedProcess[str]]


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def probe_audio(
    src: Path,
    *,
    ffprobe_exe: Path,
    runner: ProcessRunner = subprocess.run,
    allow_missing_duration: bool = False,
) -> AudioProbe:
    command = [
        str(ffprobe_exe),
        "-v",
        "error",
        "-show_entries",
        "format=duration,format_name:stream=codec_type,codec_name,sample_rate,channels",
        "-of",
        "json",
        str(src),
    ]
    completed = runner(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        creationflags=_creation_flags(),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed (rc={completed.returncode}): {(completed.stderr or '')[-1000:]}"
        )
    try:
        payload = json.loads(completed.stdout or "{}")
        audio_stream = next(
            stream
            for stream in payload.get("streams", [])
            if stream.get("codec_type") == "audio"
        )
        format_info = payload.get("format") or {}
        duration_sec = float(format_info.get("duration") or 0.0)
    except (KeyError, StopIteration, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("ffprobe returned incomplete audio metadata") from exc
    if duration_sec <= 0 and not allow_missing_duration:
        raise RuntimeError("ffprobe returned a non-positive audio duration")
    return AudioProbe(
        duration_sec=duration_sec,
        codec_name=str(audio_stream.get("codec_name") or ""),
        sample_rate=int(audio_stream.get("sample_rate") or 0),
        channels=int(audio_stream.get("channels") or 0),
        format_name=str(format_info.get("format_name") or ""),
    )


def build_ffmpeg_command(
    src: Path,
    dst: Path,
    *,
    ffmpeg_exe: Path,
    enhance_audio: bool,
    legacy_full_filters: bool = False,
) -> list[str]:
    command = [
        str(ffmpeg_exe),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
    ]
    if legacy_full_filters:
        command.extend(
            [
                "-af",
                "highpass=f=200,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11",
            ]
        )
    elif enhance_audio:
        command.extend(["-af", "highpass=f=200,afftdn=nf=-25"])
    command.extend([
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ])
    return command


def can_skip_conversion(src: Path, probe: AudioProbe, *, enhance_audio: bool) -> bool:
    return (
        not enhance_audio
        and probe.duration_sec > 0
        and src.suffix.lower() == ".wav"
        and probe.codec_name.lower() == "pcm_s16le"
        and probe.sample_rate == 16000
        and probe.channels == 1
        and "wav" in probe.format_name.lower()
    )


class AudioPreprocessor:
    def __init__(
        self,
        *,
        ffmpeg_exe: Path,
        ffprobe_exe: Path,
        temp_root: Path,
        runner: ProcessRunner = subprocess.run,
    ) -> None:
        self._ffmpeg_exe = ffmpeg_exe
        self._ffprobe_exe = ffprobe_exe
        self._temp_root = temp_root
        self._runner = runner

    @contextmanager
    def prepare(
        self,
        src: Path,
        *,
        enhance_audio: bool,
        legacy_full_filters: bool = False,
    ) -> Iterator[PreparedAudio]:
        source = src.expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Audio not found: {source}")
        started_at = time.perf_counter()
        probe = probe_audio(
            source,
            ffprobe_exe=self._ffprobe_exe,
            runner=self._runner,
            allow_missing_duration=True,
        )
        if not legacy_full_filters and can_skip_conversion(
            source,
            probe,
            enhance_audio=enhance_audio,
        ):
            yield PreparedAudio(
                path=source,
                duration_sec=probe.duration_sec,
                preprocess_sec=time.perf_counter() - started_at,
                converted=False,
            )
            return

        self._temp_root.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(tempfile.mkdtemp(prefix="whisper-rec-", dir=self._temp_root))
        destination = temp_dir / "input.wav"
        try:
            command = build_ffmpeg_command(
                source,
                destination,
                ffmpeg_exe=self._ffmpeg_exe,
                enhance_audio=enhance_audio,
                legacy_full_filters=legacy_full_filters,
            )
            completed = self._runner(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                creationflags=_creation_flags(),
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg failed (rc={completed.returncode}): {(completed.stderr or '')[-1000:]}"
                )
            if not destination.exists():
                raise RuntimeError("ffmpeg produced no WAV output")
            duration_sec = probe.duration_sec
            if duration_sec <= 0:
                duration_sec = probe_audio(
                    destination,
                    ffprobe_exe=self._ffprobe_exe,
                    runner=self._runner,
                ).duration_sec
            yield PreparedAudio(
                path=destination,
                duration_sec=duration_sec,
                preprocess_sec=time.perf_counter() - started_at,
                converted=True,
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
