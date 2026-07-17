from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from services.transcription.config import TranscriptionConfig
from services.transcription.hardware import HardwareInfo
from services.transcription.runtime import (
    TranscriptionRuntime,
    build_runtime,
    compute_runtime_fingerprint,
    resolve_runtime_selection,
)


def _hardware() -> HardwareInfo:
    return HardwareInfo(
        os_version="Windows 11",
        architecture="AMD64",
        cpu_name="AMD Ryzen 9 PRO 8945HS",
        physical_cores=8,
        logical_cores=16,
        total_memory_bytes=32 * 1024**3,
        gpus=({"name": "AMD Radeon 780M", "driver_version": "1", "adapter_ram": 0},),
        on_ac_power=True,
    )


class _Primary:
    def __init__(self) -> None:
        self.warm_calls: list[str] = []
        self.shutdown_calls = 0

    def warm(self, profile: str) -> None:
        self.warm_calls.append(profile)

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    def status(self) -> dict[str, object]:
        return {"state": "ready", "server_running": True}


class _Auto:
    def __init__(self) -> None:
        self.shutdown_calls = 0

    def transcribe(self, request: object) -> object:
        return request

    def status(self) -> dict[str, object]:
        return {"last_job": {"rtf": 0.1}}

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class TranscriptionRuntimeTests(unittest.TestCase):
    def _config(self, root: str) -> TranscriptionConfig:
        return TranscriptionConfig.from_env(Path(root), env={"LOCALAPPDATA": root})

    def test_valid_cache_selects_measured_vulkan_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = self._config(root)
            cache = {
                "measured_at": "2026-07-11T00:00:00+00:00",
                "selected": {
                    "backend": "whisper_cpp_vulkan",
                    "quality_pass": True,
                    "threads": 16,
                    "flash_attn": True,
                    "model": config.quality_model.name,
                    "median_warm_rtf": 0.1046,
                }
            }

            selection = resolve_runtime_selection(
                config,
                _hardware(),
                cache,
                available_backends={"whisper_cpp_cpu", "whisper_cpp_vulkan"},
            )

            self.assertEqual(selection.backend, "whisper_cpp_vulkan")
            self.assertEqual(selection.threads, 16)
            self.assertTrue(selection.flash_attn)
            self.assertEqual(selection.balanced_model, config.quality_model)
            self.assertTrue(selection.benchmark_cached)
            self.assertEqual(selection.selected_rtf, 0.1046)
            self.assertEqual(
                selection.benchmark_measured_at,
                "2026-07-11T00:00:00+00:00",
            )

    def test_cache_miss_uses_cpu_without_running_a_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = self._config(root)

            selection = resolve_runtime_selection(
                config,
                _hardware(),
                None,
                available_backends={"whisper_cpp_cpu", "whisper_cpp_vulkan"},
            )

            self.assertEqual(selection.backend, "whisper_cpp_cpu")
            self.assertEqual(selection.threads, 10)
            self.assertFalse(selection.benchmark_cached)
            self.assertIsNone(selection.selected_rtf)

    def test_quality_gate_changes_invalidate_runtime_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            base = self._config(root)

            original = compute_runtime_fingerprint(base, _hardware())
            stricter_similarity = compute_runtime_fingerprint(
                replace(base, min_similarity=0.99),
                _hardware(),
            )
            stricter_glossary = compute_runtime_fingerprint(
                replace(base, max_glossary_recall_drop=0.01),
                _hardware(),
            )

            self.assertNotEqual(original, stricter_similarity)
            self.assertNotEqual(original, stricter_glossary)

    def test_baseline_configuration_invalidates_runtime_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            baseline_cli = root_path / "legacy-cli.exe"
            baseline_cli.write_bytes(b"first-build")
            base = replace(
                self._config(root),
                baseline_cli=baseline_cli,
                baseline_threads=8,
            )

            original = compute_runtime_fingerprint(base, _hardware())
            different_threads = compute_runtime_fingerprint(
                replace(base, baseline_threads=12),
                _hardware(),
            )
            baseline_cli.write_bytes(b"second-build")
            different_binary = compute_runtime_fingerprint(base, _hardware())

            self.assertNotEqual(original, different_threads)
            self.assertNotEqual(original, different_binary)

    def test_explicit_threads_and_flash_override_cached_values(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = replace(self._config(root), threads=12, flash_attn="off")
            cache = {
                "selected": {
                    "backend": "whisper_cpp_vulkan",
                    "quality_pass": True,
                    "threads": 16,
                    "flash_attn": True,
                    "median_warm_rtf": 0.1,
                }
            }

            selection = resolve_runtime_selection(
                config,
                _hardware(),
                cache,
                available_backends={"whisper_cpp_cpu", "whisper_cpp_vulkan"},
            )

            self.assertEqual(selection.threads, 12)
            self.assertFalse(selection.flash_attn)

    def test_lifespan_warms_primary_once_and_shutdown_closes_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = self._config(root)
            primary = _Primary()
            auto = _Auto()
            selection = resolve_runtime_selection(
                config,
                _hardware(),
                None,
                available_backends={"whisper_cpp_cpu"},
            )
            runtime = TranscriptionRuntime(
                config=config,
                hardware=_hardware(),
                selection=selection,
                auto_transcriber=auto,
                primary=primary,
                fingerprint="fingerprint",
            )

            runtime.start()
            status = runtime.status()
            runtime.shutdown()

            self.assertEqual(primary.warm_calls, ["balanced"])
            self.assertEqual(auto.shutdown_calls, 1)
            self.assertEqual(status["backend"], "whisper_cpp_cpu")
            self.assertEqual(status["server"]["state"], "ready")
            self.assertEqual(status["last_job"]["rtf"], 0.1)
            self.assertNotIn("fingerprint", status)

    def test_factory_builds_cached_vulkan_server_with_cpu_cli_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            base = self._config(root)
            paths = {
                name: root_path / name
                for name in (
                    "cpu-cli.exe",
                    "cpu-server.exe",
                    "vulkan-cli.exe",
                    "vulkan-server.exe",
                    "balanced.bin",
                    "quality.bin",
                    "vad.bin",
                )
            }
            for path in paths.values():
                path.write_bytes(path.name.encode("ascii"))
            config = replace(
                base,
                cpu_cli=paths["cpu-cli.exe"],
                cpu_server=paths["cpu-server.exe"],
                vulkan_cli=paths["vulkan-cli.exe"],
                vulkan_server=paths["vulkan-server.exe"],
                balanced_model=paths["balanced.bin"],
                quality_model=paths["quality.bin"],
                vad_model=paths["vad.bin"],
                benchmark_cache=root_path / "cache.json",
                temp_dir=root_path / "temp",
                server_log=root_path / "server.log",
            )
            fingerprint = compute_runtime_fingerprint(config, _hardware())
            from services.transcription.benchmark import BenchmarkCache

            BenchmarkCache(config.benchmark_cache).save(
                fingerprint,
                {
                    "measured_at": "2026-07-11T00:00:00+00:00",
                    "selected": {
                        "backend": "whisper_cpp_vulkan",
                        "quality_pass": True,
                        "threads": 16,
                        "flash_attn": True,
                        "model": paths["quality.bin"].name,
                        "median_warm_rtf": 0.11,
                    },
                    "cpu_fallback": {
                        "threads": 12,
                        "model": paths["quality.bin"].name,
                    },
                },
            )

            runtime = build_runtime(config, hardware=_hardware())
            status = runtime.status()

            self.assertEqual(status["backend"], "whisper_cpp_vulkan")
            self.assertEqual(status["threads"], 16)
            self.assertEqual(status["model"], "quality.bin")
            self.assertTrue(status["benchmark"]["cached"])
            self.assertIsNotNone(status["benchmark"]["measured_at"])
            self.assertTrue(status["executables"]["vulkan_server"])
            self.assertIsNotNone(runtime.primary)

    def test_factory_degrades_to_direct_cpu_cli_when_server_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            base = self._config(root)
            cpu_cli = root_path / "cpu-cli.exe"
            model = root_path / "balanced.bin"
            quality = root_path / "quality.bin"
            cpu_cli.write_bytes(b"cli")
            model.write_bytes(b"model")
            quality.write_bytes(b"quality")
            config = replace(
                base,
                cpu_cli=cpu_cli,
                cpu_server=root_path / "missing-server.exe",
                vulkan_server=root_path / "missing-vulkan-server.exe",
                balanced_model=model,
                quality_model=quality,
                vad_model=root_path / "missing-vad.bin",
                benchmark_cache=root_path / "cache.json",
            )

            runtime = build_runtime(config, hardware=_hardware())

            self.assertEqual(runtime.status()["backend"], "whisper_cpp_cpu")
            self.assertIsNone(runtime.primary)

    def test_explicit_cli_backend_bypasses_available_cpu_server(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            base = self._config(root)
            cpu_cli = root_path / "cpu-cli.exe"
            cpu_server = root_path / "cpu-server.exe"
            balanced = root_path / "balanced.bin"
            quality = root_path / "quality.bin"
            for path in (cpu_cli, cpu_server, balanced, quality):
                path.write_bytes(b"x")
            config = replace(
                base,
                backend="whisper_cpp_cli",
                cpu_cli=cpu_cli,
                cpu_server=cpu_server,
                vulkan_server=root_path / "missing-vulkan-server.exe",
                balanced_model=balanced,
                quality_model=quality,
                vad_model=root_path / "missing-vad.bin",
                benchmark_cache=root_path / "cache.json",
            )

            runtime = build_runtime(config, hardware=_hardware())

            self.assertEqual(runtime.status()["backend"], "whisper_cpp_cli")
            self.assertIsNone(runtime.primary)


if __name__ == "__main__":
    unittest.main()
