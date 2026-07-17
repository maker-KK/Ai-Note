"""Short-lived pycaw worker used by services.audio_control."""

from __future__ import annotations

import json
import sys
from typing import Any

import comtypes
from pycaw.pycaw import AudioUtilities

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _resolve_default_mic() -> tuple[Any, str | None]:
    mic = AudioUtilities.GetMicrophone()
    if mic is None:
        raise RuntimeError("기본 마이크를 찾을 수 없습니다.")

    device = AudioUtilities.CreateDevice(mic)
    if device is None:
        raise RuntimeError("기본 마이크 장치 정보를 읽지 못했습니다.")

    return device.EndpointVolume, device.FriendlyName


def _snapshot(vol: Any, name: str | None) -> dict[str, Any]:
    return {
        "available": True,
        "name": name or "기본 마이크",
        "muted": bool(vol.GetMute()),
        "volume": round(vol.GetMasterVolumeLevelScalar(), 3),
    }


def _run(command: str) -> dict[str, Any]:
    comtypes.CoInitialize()
    try:
        vol, name = _resolve_default_mic()
        if command == "toggle":
            vol.SetMute(0 if bool(vol.GetMute()) else 1, None)
        elif command == "set-volume":
            if len(sys.argv) < 3:
                raise RuntimeError("volume argument missing")
            level = max(0.0, min(1.0, float(sys.argv[2])))
            vol.SetMasterVolumeLevelScalar(level, None)
        return _snapshot(vol, name)
    finally:
        comtypes.CoUninitialize()


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "state"
    if command not in {"state", "toggle", "set-volume"}:
        print(json.dumps({"available": False, "error": "unknown command"}, ensure_ascii=False))
        return 2

    try:
        print(json.dumps(_run(command), ensure_ascii=False))
        return 0
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"available": False, "error": str(e)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
