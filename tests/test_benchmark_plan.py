from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from services.transcription.benchmark_runtime import build_benchmark_plan
from services.transcription.config import TranscriptionConfig
from services.transcription.hardware import HardwareInfo


class BenchmarkPlanTests(unittest.TestCase):
    def test_baseline_replays_legacy_cli_with_fixed_eight_threads(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            legacy_cli = root_path / "legacy-cli.exe"
            cpu_cli = root_path / "cpu-cli.exe"
            vulkan_cli = root_path / "vulkan-cli.exe"
            cpu_server = root_path / "cpu-server.exe"
            balanced = root_path / "balanced.bin"
            quality = root_path / "quality.bin"
            for path in (
                legacy_cli,
                cpu_cli,
                vulkan_cli,
                cpu_server,
                balanced,
                quality,
            ):
                path.write_bytes(path.name.encode("ascii"))
            config = TranscriptionConfig.from_env(
                root_path,
                env={
                    "LOCALAPPDATA": root,
                    "WHISPER_CLI": str(legacy_cli),
                    "WHISPER_CPP_CPU_CLI": str(cpu_cli),
                    "WHISPER_CPP_CPU_SERVER": str(cpu_server),
                    "WHISPER_CPP_VULKAN_CLI": str(vulkan_cli),
                    "WHISPER_MODEL_BALANCED": str(balanced),
                    "WHISPER_MODEL_QUALITY": str(quality),
                },
            )
            hardware = HardwareInfo(
                os_version="Windows 11",
                architecture="AMD64",
                cpu_name="AMD Ryzen 9 PRO 8945HS",
                physical_cores=8,
                logical_cores=16,
                total_memory_bytes=32 * 1024**3,
                gpus=(),
                on_ac_power=True,
            )

            plan = build_benchmark_plan(config, hardware)

            baseline_backend = plan.baseline._backend
            self.assertEqual(baseline_backend.executable, legacy_cli.resolve())
            self.assertEqual(baseline_backend.threads, 8)
            self.assertIsNone(baseline_backend.flash_attn)
            plan.close()

    def test_plan_contains_mandatory_cpu_vulkan_flash_and_thread_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            base = TranscriptionConfig.from_env(root_path, env={"LOCALAPPDATA": root})
            paths = {
                name: root_path / name
                for name in (
                    "cpu-cli.exe",
                    "cpu-server.exe",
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
                baseline_cli=paths["cpu-cli.exe"],
                cpu_server=paths["cpu-server.exe"],
                vulkan_server=paths["vulkan-server.exe"],
                balanced_model=paths["balanced.bin"],
                quality_model=paths["quality.bin"],
                vad_model=paths["vad.bin"],
                temp_dir=root_path / "temp",
                server_log=root_path / "server.log",
            )
            hardware = HardwareInfo(
                os_version="Windows 11",
                architecture="AMD64",
                cpu_name="AMD Ryzen 9 PRO 8945HS",
                physical_cores=8,
                logical_cores=16,
                total_memory_bytes=32 * 1024**3,
                gpus=({"name": "AMD Radeon 780M", "driver_version": "1", "adapter_ram": 0},),
                on_ac_power=True,
            )

            plan = build_benchmark_plan(config, hardware)

            cpu = [item for item in plan.candidates if item.backend == "whisper_cpp_cpu"]
            vulkan = [item for item in plan.candidates if item.backend == "whisper_cpp_vulkan"]
            self.assertEqual({item.threads for item in cpu}, {4, 7, 8, 10})
            self.assertEqual({item.flash_attn for item in cpu}, {False, True})
            self.assertEqual({item.threads for item in vulkan}, {16})
            self.assertEqual({item.flash_attn for item in vulkan}, {False, True})
            self.assertTrue(all(item.model == "balanced.bin" for item in plan.candidates))
            self.assertNotIn("faster", " ".join(item.name for item in plan.candidates))
            self.assertEqual(plan.baseline_model, "quality.bin")
            candidate_ports = [item.run._backend.manager.port for item in plan.candidates]
            self.assertNotIn(config.server_port, candidate_ports)
            self.assertEqual(len(candidate_ports), len(set(candidate_ports)))
            plan.close()

    def test_missing_backend_is_skipped_but_cpu_baseline_remains_required(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            base = TranscriptionConfig.from_env(root_path, env={"LOCALAPPDATA": root})
            cpu_cli = root_path / "cpu-cli.exe"
            cpu_server = root_path / "cpu-server.exe"
            balanced = root_path / "balanced.bin"
            quality = root_path / "quality.bin"
            for path in (cpu_cli, cpu_server, balanced, quality):
                path.write_bytes(b"x")
            config = replace(
                base,
                cpu_cli=cpu_cli,
                baseline_cli=cpu_cli,
                cpu_server=cpu_server,
                vulkan_server=root_path / "missing-vulkan.exe",
                balanced_model=balanced,
                quality_model=quality,
                vad_model=root_path / "missing-vad.bin",
            )
            hardware = HardwareInfo(
                os_version="Windows 11",
                architecture="AMD64",
                cpu_name="AMD CPU",
                physical_cores=4,
                logical_cores=8,
                total_memory_bytes=16 * 1024**3,
                gpus=(),
                on_ac_power=False,
            )

            plan = build_benchmark_plan(config, hardware)

            self.assertTrue(plan.candidates)
            self.assertTrue(all(item.backend == "whisper_cpp_cpu" for item in plan.candidates))
            plan.close()


if __name__ == "__main__":
    unittest.main()
