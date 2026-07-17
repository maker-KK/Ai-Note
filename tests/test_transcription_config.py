from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from services.transcription.config import TranscriptionConfig


class TranscriptionConfigTests(unittest.TestCase):
    def test_defaults_are_windows_local_and_backward_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            project_root = Path(root) / "app"
            local_app_data = Path(root) / "Local App Data"
            legacy_cli = Path(root) / "whisper.cpp" / "build" / "bin" / "Release" / "whisper-cli.exe"
            legacy_model = Path(root) / "whisper.cpp" / "models" / "ggml-large-v3-turbo.bin"
            vad_model = Path(root) / "whisper.cpp" / "models" / "ggml-silero-v6.2.0.bin"
            config = TranscriptionConfig.from_env(
                project_root,
                env={
                    "LOCALAPPDATA": str(local_app_data),
                    "WHISPER_CLI": str(legacy_cli),
                    "WHISPER_MODEL": str(legacy_model),
                    "WHISPER_VAD_MODEL": str(vad_model),
                    "WHISPER_THREADS": "auto",
                },
            )

            self.assertEqual(config.backend, "auto")
            self.assertEqual(config.default_profile, "balanced")
            self.assertEqual(config.max_concurrency, 1)
            self.assertEqual(config.threads, "auto")
            self.assertEqual(config.flash_attn, "auto")
            self.assertEqual(config.server_host, "127.0.0.1")
            self.assertEqual(config.server_port, 8766)
            self.assertFalse(config.enhance_default)
            self.assertFalse(config.save_raw_json)
            self.assertEqual(config.vulkan_cli, legacy_cli.resolve())
            self.assertEqual(config.vulkan_server, legacy_cli.with_name("whisper-server.exe").resolve())
            self.assertEqual(config.balanced_model, legacy_model.resolve())
            self.assertEqual(config.quality_model, legacy_model.resolve())
            self.assertEqual(
                config.temp_dir,
                (local_app_data / "AiNote" / "temp").resolve(),
            )

    def test_explicit_values_are_parsed_without_import_time_globals(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = TranscriptionConfig.from_env(
                Path(root),
                env={
                    "TRANSCRIBER_BACKEND": "whisper_cpp_cpu",
                    "TRANSCRIPTION_PROFILE": "quality",
                    "TRANSCRIPTION_MAX_CONCURRENCY": "2",
                    "WHISPER_THREADS": "12",
                    "WHISPER_FLASH_ATTN": "off",
                    "AUDIO_ENHANCE_DEFAULT": "1",
                    "WHISPER_SAVE_RAW_JSON": "yes",
                },
            )

            self.assertEqual(config.backend, "whisper_cpp_cpu")
            self.assertEqual(config.default_profile, "quality")
            self.assertEqual(config.max_concurrency, 2)
            self.assertEqual(config.threads, 12)
            self.assertEqual(config.flash_attn, "off")
            self.assertTrue(config.enhance_default)
            self.assertTrue(config.save_raw_json)

    def test_quality_model_resolves_to_full_large_v3_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            model_root = Path(root) / "models"
            turbo_model = model_root / "ggml-large-v3-turbo.bin"
            full_model = model_root / "ggml-large-v3.bin"

            config = TranscriptionConfig.from_env(
                Path(root),
                env={
                    "WHISPER_MODEL_BALANCED": str(turbo_model),
                    "WHISPER_MODEL_QUALITY": str(full_model),
                },
            )

            self.assertEqual(config.balanced_model, turbo_model.resolve())
            self.assertEqual(config.quality_model, full_model.resolve())
            self.assertNotEqual(config.balanced_model, config.quality_model)

    def test_non_local_server_binding_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "127.0.0.1"):
                TranscriptionConfig.from_env(
                    Path(root),
                    env={"WHISPER_SERVER_HOST": "0.0.0.0"},
                )

    def test_invalid_profile_and_thread_values_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                TranscriptionConfig.from_env(
                    Path(root),
                    env={"TRANSCRIPTION_PROFILE": "unknown"},
                )
            with self.assertRaises(ValueError):
                TranscriptionConfig.from_env(
                    Path(root),
                    env={"WHISPER_THREADS": "zero"},
                )


if __name__ == "__main__":
    unittest.main()
