"""Crash-isolated Windows microphone control.

pycaw/comtypes can crash the hosting Python process in _ctypes.pyd on some
Windows audio stack states. Keep FastAPI safe by doing all COM work in a short
child process and only exchanging JSON with it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("whisper-recorder.audio")

_WORKER = Path(__file__).with_name("audio_worker.py")
_TIMEOUT_SECONDS = float(os.environ.get("AUDIO_CONTROL_TIMEOUT", "12"))


def _run_worker(command: str, *args: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [sys.executable, str(_WORKER), command, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        logger.warning("audio worker timed out: %s", command)
        return {"available": False, "error": "마이크 상태 확인 시간이 초과되었습니다."}
    except Exception as e:  # noqa: BLE001
        logger.warning("audio worker launch failed: %s", e)
        return {"available": False, "error": str(e)}

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        logger.warning("audio worker failed rc=%s: %s", proc.returncode, detail[-500:])
        return {
            "available": False,
            "error": detail[-500:] or f"audio worker failed with code {proc.returncode}",
        }

    try:
        data = json.loads((proc.stdout or "").strip())
    except json.JSONDecodeError as e:
        logger.warning("audio worker returned invalid JSON: %s", e)
        return {"available": False, "error": "마이크 상태 응답을 읽지 못했습니다."}

    if data.get("available") and command == "toggle":
        logger.info("toggled mic mute name=%s muted=%s", data.get("name"), data.get("muted"))
    if data.get("available") and command == "set-volume":
        logger.info("set mic volume name=%s volume=%s", data.get("name"), data.get("volume"))
    return data


def get_mic_state() -> dict[str, Any]:
    return _run_worker("state")


def toggle_mic_mute() -> dict[str, Any]:
    return _run_worker("toggle")


def set_mic_volume(volume: float) -> dict[str, Any]:
    level = max(0.0, min(1.0, float(volume)))
    return _run_worker("set-volume", f"{level:.4f}")
