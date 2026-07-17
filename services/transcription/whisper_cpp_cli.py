"""Safe whisper.cpp CLI backend used directly and as the final fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable

from services.transcription.profiles import TranscriptionProfile
from services.transcription.types import BackendTranscription, TranscriptionRequest


ProcessRunner = Callable[..., subprocess.CompletedProcess[str]]


class WhisperCppCliTranscriber:
    def __init__(
        self,
        *,
        backend: str,
        executable: Path,
        models: dict[str, Path],
        vad_model: Path | None,
        threads: int,
        flash_attn: bool | None,
        no_gpu: bool = False,
        save_raw_json: bool = False,
        raw_json_dir: Path | None = None,
        temp_root: Path | None = None,
        runner: ProcessRunner = subprocess.run,
        clock: Callable[[], float] = time.perf_counter,
        timeout_sec: float = 3600.0,
    ) -> None:
        self.backend = backend
        self.executable = executable.expanduser().resolve()
        self.models = {key: value.expanduser().resolve() for key, value in models.items()}
        self.vad_model = vad_model.expanduser().resolve() if vad_model else None
        self.threads = max(1, int(threads))
        self.flash_attn = None if flash_attn is None else bool(flash_attn)
        self.no_gpu = bool(no_gpu)
        self.save_raw_json = bool(save_raw_json)
        self.raw_json_dir = raw_json_dir.expanduser().resolve() if raw_json_dir else None
        self.temp_root = temp_root.expanduser().resolve() if temp_root else None
        self._runner = runner
        self._clock = clock
        self._timeout_sec = timeout_sec

    def transcribe_wav(
        self,
        wav_path: Path,
        request: TranscriptionRequest,
        profile: TranscriptionProfile,
    ) -> BackendTranscription:
        wav = wav_path.expanduser().resolve()
        model = self.models.get(profile.model_key)
        if not self.executable.exists():
            raise RuntimeError(f"whisper-cli missing: {self.executable}")
        if model is None or not model.exists():
            raise RuntimeError(f"whisper model missing for profile {profile.name}: {model}")
        if not wav.exists():
            raise FileNotFoundError(f"Audio not found: {wav}")

        if self.temp_root:
            self.temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="whisper-cli-", dir=self.temp_root) as temp_dir:
            output_prefix = Path(temp_dir) / "out"
            command = self._build_command(wav, model, output_prefix, request, profile)
            started_at = self._clock()
            completed = self._runner(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout_sec,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            inference_sec = max(0.0, self._clock() - started_at)
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "")[-2000:]
                raise RuntimeError(
                    f"whisper-cli failed (rc={completed.returncode}): {detail}"
                )

            json_path = output_prefix.with_suffix(".json")
            if not json_path.exists():
                raise RuntimeError("whisper-cli produced no JSON output")
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise RuntimeError("whisper-cli produced invalid JSON output") from exc
            if self.save_raw_json and self.raw_json_dir:
                self.raw_json_dir.mkdir(parents=True, exist_ok=True)
                destination = self.raw_json_dir / f"{wav.stem}-{uuid.uuid4().hex}.json"
                shutil.copy2(json_path, destination)

        segments, text = _parse_cli_json(raw)
        return BackendTranscription(
            text=text,
            segments=segments,
            backend=self.backend,
            model=model.name,
            threads=self.threads,
            inference_sec=inference_sec,
            cold_start=True,
            extra={"flash_attn": self.flash_attn, "transport": "cli"},
        )

    def _build_command(
        self,
        wav: Path,
        model: Path,
        output_prefix: Path,
        request: TranscriptionRequest,
        profile: TranscriptionProfile,
    ) -> list[str]:
        command = [
            str(self.executable),
            "-m",
            str(model),
            "-f",
            str(wav),
            "-l",
            request.language or "auto",
            "-oj",
            "-of",
            str(output_prefix),
            "-t",
            str(self.threads),
            "-p",
            "1",
            "--no-prints",
            "--max-context",
            "0",
            "--beam-size",
            str(profile.beam_size),
            "--best-of",
            str(profile.best_of),
        ]
        if self.flash_attn is not None:
            command.append("--flash-attn" if self.flash_attn else "--no-flash-attn")
        if profile.no_fallback:
            command.append("--no-fallback")
        if self.no_gpu:
            command.append("--no-gpu")
        if self.vad_model and self.vad_model.exists():
            command.extend(
                [
                    "--vad",
                    "--vad-model",
                    str(self.vad_model),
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
        if request.initial_prompt:
            command.extend(
                ["--prompt", request.initial_prompt, "--carry-initial-prompt"]
            )
        return command


def _parse_cli_json(raw: dict[str, object]) -> tuple[list[dict[str, object]], str]:
    segments: list[dict[str, object]] = []
    parts: list[str] = []
    transcription = raw.get("transcription")
    if not isinstance(transcription, list):
        raise RuntimeError("whisper-cli JSON is missing transcription segments")
    for item in transcription:
        if not isinstance(item, dict):
            continue
        offsets = item.get("offsets") if isinstance(item.get("offsets"), dict) else {}
        text = str(item.get("text") or "").strip()
        segment = {
            "start": float(offsets.get("from") or 0.0) / 1000.0,
            "end": float(offsets.get("to") or 0.0) / 1000.0,
            "text": text,
        }
        segments.append(segment)
        if text:
            parts.append(text)
    return segments, " ".join(parts).strip()
