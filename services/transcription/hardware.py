"""Hardware discovery helpers used by backend selection and benchmarks."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class HardwareInfo:
    os_version: str
    architecture: str
    cpu_name: str
    physical_cores: int
    logical_cores: int
    total_memory_bytes: int
    gpus: tuple[dict[str, Any], ...]
    on_ac_power: bool | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def detect_hardware(
    *,
    psutil_module: Any | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    system_name: str | None = None,
    os_version: str | None = None,
    architecture: str | None = None,
) -> HardwareInfo:
    if psutil_module is None:
        import psutil as psutil_module  # type: ignore[no-redef]

    detected_system = system_name or platform.system()
    detected_os = os_version or f"{detected_system} {platform.release()} {platform.version()}"
    detected_arch = architecture or platform.machine()
    physical = psutil_module.cpu_count(logical=False) or 1
    logical = psutil_module.cpu_count(logical=True) or physical
    total_memory = int(psutil_module.virtual_memory().total)
    battery = psutil_module.sensors_battery()
    on_ac_power = None if battery is None else bool(battery.power_plugged)
    cpu_name = platform.processor() or "Unknown CPU"
    gpus: tuple[dict[str, Any], ...] = ()

    if detected_system.casefold() == "windows":
        script = (
            "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 "
            "Name,NumberOfCores,NumberOfLogicalProcessors; "
            "$gpus = @(Get-CimInstance Win32_VideoController | Select-Object "
            "Name,DriverVersion,AdapterRAM); "
            "[pscustomobject]@{cpu=$cpu;gpus=$gpus} | "
            "ConvertTo-Json -Depth 4 -Compress"
        )
        completed = runner(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0:
            try:
                payload = json.loads(completed.stdout or "{}")
                cpu = payload.get("cpu") if isinstance(payload, dict) else None
                if isinstance(cpu, dict):
                    cpu_name = str(cpu.get("Name") or cpu_name).strip()
                    physical = int(cpu.get("NumberOfCores") or physical)
                    logical = int(cpu.get("NumberOfLogicalProcessors") or logical)
                raw_gpus = payload.get("gpus", []) if isinstance(payload, dict) else []
                if isinstance(raw_gpus, dict):
                    raw_gpus = [raw_gpus]
                gpus = tuple(
                    {
                        "name": str(gpu.get("Name") or "").strip(),
                        "driver_version": str(gpu.get("DriverVersion") or "").strip(),
                        "adapter_ram": int(gpu.get("AdapterRAM") or 0),
                    }
                    for gpu in raw_gpus
                    if isinstance(gpu, dict)
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                pass

    return HardwareInfo(
        os_version=detected_os,
        architecture=detected_arch,
        cpu_name=cpu_name,
        physical_cores=int(physical),
        logical_cores=int(logical),
        total_memory_bytes=total_memory,
        gpus=gpus,
        on_ac_power=on_ac_power,
    )


def hardware_fingerprint(
    hardware: HardwareInfo,
    *,
    whisper_commit: str,
    model_sha256: str,
    backend_build: str,
) -> str:
    normalized_gpus = sorted(
        (
            {
                "name": str(gpu.get("name") or "").strip(),
                "driver_version": str(gpu.get("driver_version") or "").strip(),
                "adapter_ram": int(gpu.get("adapter_ram") or 0),
            }
            for gpu in hardware.gpus
        ),
        key=lambda item: (item["name"].casefold(), item["driver_version"], item["adapter_ram"]),
    )
    payload = {
        "os_version": hardware.os_version.strip(),
        "architecture": hardware.architecture.strip(),
        "cpu_name": hardware.cpu_name.strip(),
        "physical_cores": int(hardware.physical_cores),
        "logical_cores": int(hardware.logical_cores),
        "total_memory_bytes": int(hardware.total_memory_bytes),
        "gpus": normalized_gpus,
        "on_ac_power": hardware.on_ac_power,
        "whisper_commit": whisper_commit.strip(),
        "model_sha256": model_sha256.strip().lower(),
        "backend_build": backend_build.strip().lower(),
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def thread_candidates(physical_cores: int, logical_cores: int) -> list[int]:
    physical = max(1, int(physical_cores or 1))
    logical = max(physical, int(logical_cores or physical))
    return sorted(
        {
            max(1, physical // 2),
            max(1, physical - 1),
            physical,
            min(logical, physical + 2),
        }
    )
