from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from services.transcription.benchmark import BenchmarkCache, select_best_candidate
from services.transcription.hardware import (
    HardwareInfo,
    detect_hardware,
    file_sha256,
    hardware_fingerprint,
)


class _Memory:
    total = 32 * 1024**3


class _Battery:
    power_plugged = True


class _Psutil:
    @staticmethod
    def cpu_count(*, logical: bool) -> int:
        return 16 if logical else 8

    @staticmethod
    def virtual_memory() -> _Memory:
        return _Memory()

    @staticmethod
    def sensors_battery() -> _Battery:
        return _Battery()


class _PowerShellRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, kwargs))
        payload = {
            "cpu": {
                "Name": "AMD Ryzen 9 PRO 8945HS",
                "NumberOfCores": 8,
                "NumberOfLogicalProcessors": 16,
            },
            "gpus": [
                {
                    "Name": "AMD Radeon(TM) Graphics",
                    "DriverVersion": "32.0.12019.1028",
                    "AdapterRAM": 1073741824,
                }
            ],
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")


class TranscriptionBenchmarkTests(unittest.TestCase):
    def test_windows_hardware_detection_uses_cim_without_shell(self) -> None:
        runner = _PowerShellRunner()

        hardware = detect_hardware(
            psutil_module=_Psutil,
            runner=runner,
            system_name="Windows",
            os_version="Windows 11 10.0.26100",
            architecture="AMD64",
        )

        command, kwargs = runner.calls[0]
        rendered = " ".join(command)
        self.assertIn("Get-CimInstance", rendered)
        self.assertNotIn("wmic", rendered.lower())
        self.assertNotIn("shell", kwargs)
        self.assertEqual(hardware.cpu_name, "AMD Ryzen 9 PRO 8945HS")
        self.assertEqual(hardware.physical_cores, 8)
        self.assertEqual(hardware.logical_cores, 16)
        self.assertEqual(hardware.gpus[0]["name"], "AMD Radeon(TM) Graphics")
        self.assertTrue(hardware.on_ac_power)

    def test_file_sha256_streams_model_identity(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.bin"
            path.write_bytes(b"abc")

            self.assertEqual(
                file_sha256(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_hardware_fingerprint_is_stable_but_invalidates_material_changes(self) -> None:
        first = HardwareInfo(
            os_version="Windows 11 10.0.26100",
            architecture="AMD64",
            cpu_name="AMD Ryzen 9 PRO 8945HS",
            physical_cores=8,
            logical_cores=16,
            total_memory_bytes=32 * 1024**3,
            gpus=(
                {"name": "AMD Radeon 780M", "driver_version": "1.2", "adapter_ram": 1024},
                {"name": "Virtual Display", "driver_version": "1", "adapter_ram": 0},
            ),
            on_ac_power=True,
        )
        reordered = HardwareInfo(**{**first.to_dict(), "gpus": tuple(reversed(first.gpus))})

        fingerprint = hardware_fingerprint(
            first,
            whisper_commit="fc67457",
            model_sha256="abc",
            backend_build="vulkan",
        )
        self.assertEqual(
            fingerprint,
            hardware_fingerprint(
                reordered,
                whisper_commit="fc67457",
                model_sha256="abc",
                backend_build="vulkan",
            ),
        )
        self.assertNotEqual(
            fingerprint,
            hardware_fingerprint(
                first,
                whisper_commit="fc67457",
                model_sha256="changed",
                backend_build="vulkan",
            ),
        )

    def test_cache_requires_matching_fingerprint_and_tolerates_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cache.json"
            cache = BenchmarkCache(path)
            payload = {"selected": {"backend": "whisper_cpp_vulkan", "median_warm_rtf": 0.1}}
            cache.save("fingerprint-a", payload)

            self.assertEqual(cache.load("fingerprint-a"), payload)
            self.assertIsNone(cache.load("fingerprint-b"))
            path.write_text("{broken", encoding="utf-8")
            self.assertIsNone(cache.load("fingerprint-a"))

    def test_best_candidate_must_pass_quality_gate(self) -> None:
        candidates = [
            {"backend": "fast-but-bad", "median_warm_rtf": 0.05, "quality_pass": False},
            {"backend": "cpu", "median_warm_rtf": 0.40, "quality_pass": True},
            {"backend": "vulkan", "median_warm_rtf": 0.10, "quality_pass": True},
        ]

        self.assertEqual(select_best_candidate(candidates)["backend"], "vulkan")
        with self.assertRaises(ValueError):
            select_best_candidate([{**candidates[0]}])

    def test_cache_does_not_embed_original_audio_path(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cache.json"
            cache = BenchmarkCache(path)
            cache.save("fingerprint", {"selected": {"backend": "cpu"}})

            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("audio_path", json.dumps(raw))


if __name__ == "__main__":
    unittest.main()
