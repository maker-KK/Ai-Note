from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from services.transcription.profiles import get_profile
from services.transcription.types import TranscriptionRequest
from services.transcription.whisper_cpp_cli import WhisperCppCliTranscriber


class _CliRunner:
    def __init__(self, payload: dict[str, object], *, returncode: int = 0) -> None:
        self.payload = payload
        self.returncode = returncode
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, kwargs))
        if self.returncode == 0:
            output_prefix = Path(command[command.index("-of") + 1])
            output_prefix.with_suffix(".json").write_text(
                json.dumps(self.payload, ensure_ascii=False),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, self.returncode, "", "failed")


class WhisperCppCliTests(unittest.TestCase):
    def test_legacy_baseline_can_preserve_cli_default_flash_setting(self) -> None:
        runner = _CliRunner({"transcription": []})
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable = root_path / "whisper-cli.exe"
            model = root_path / "model.bin"
            wav = root_path / "audio.wav"
            for path in (executable, model, wav):
                path.write_bytes(b"x")
            transcriber = WhisperCppCliTranscriber(
                backend="whisper_cpp_legacy_cli",
                executable=executable,
                models={"balanced": model, "quality": model},
                vad_model=None,
                threads=8,
                flash_attn=None,
                runner=runner,
            )

            transcriber.transcribe_wav(
                wav,
                TranscriptionRequest(audio_path=wav, transcription_profile="quality"),
                get_profile("quality"),
            )

            command = runner.calls[0][0]
            self.assertNotIn("--flash-attn", command)
            self.assertNotIn("--no-flash-attn", command)

    def test_cli_uses_safe_argv_and_preserves_decoding_contract(self) -> None:
        payload = {
            "transcription": [
                {"offsets": {"from": 0, "to": 1250}, "text": " 첫 문장 "},
                {"offsets": {"from": 1250, "to": 2500}, "text": "둘째 문장"},
            ]
        }
        runner = _CliRunner(payload)
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable = root_path / "build with spaces" / "whisper-cli.exe"
            model = root_path / "models with spaces" / "turbo q5.bin"
            vad_model = root_path / "models with spaces" / "silero.bin"
            wav = root_path / "audio with spaces.wav"
            for path in (executable, model, vad_model, wav):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            transcriber = WhisperCppCliTranscriber(
                backend="whisper_cpp_vulkan",
                executable=executable,
                models={"balanced": model, "quality": model},
                vad_model=vad_model,
                threads=16,
                flash_attn=True,
                save_raw_json=False,
                raw_json_dir=root_path / "raw",
                runner=runner,
                clock=iter([10.0, 12.5]).__next__,
            )
            request = TranscriptionRequest(
                audio_path=wav,
                language="ko",
                initial_prompt="용어집",
                transcription_profile="fast",
            )

            result = transcriber.transcribe_wav(wav, request, get_profile("fast"))

            command, kwargs = runner.calls[0]
            self.assertEqual(command[0], str(executable.resolve()))
            self.assertIn(str(wav.resolve()), command)
            self.assertIn(str(model.resolve()), command)
            self.assertIn("--max-context", command)
            self.assertEqual(command[command.index("--max-context") + 1], "0")
            self.assertIn("--no-fallback", command)
            self.assertIn("--flash-attn", command)
            self.assertIn("--vad", command)
            self.assertEqual(command[command.index("--prompt") + 1], "용어집")
            self.assertNotIn("shell", kwargs)
            self.assertEqual(result.text, "첫 문장 둘째 문장")
            self.assertEqual(result.segments[1]["end"], 2.5)
            self.assertEqual(result.inference_sec, 2.5)
            self.assertFalse((root_path / "raw").exists())

    def test_cli_failure_surfaces_bounded_stderr(self) -> None:
        runner = _CliRunner({}, returncode=9)
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable = root_path / "whisper-cli.exe"
            model = root_path / "model.bin"
            wav = root_path / "audio.wav"
            for path in (executable, model, wav):
                path.write_bytes(b"x")
            transcriber = WhisperCppCliTranscriber(
                backend="whisper_cpp_cpu",
                executable=executable,
                models={"balanced": model, "quality": model},
                vad_model=None,
                threads=12,
                flash_attn=False,
                runner=runner,
            )

            with self.assertRaisesRegex(RuntimeError, "whisper-cli failed.*rc=9"):
                transcriber.transcribe_wav(
                    wav,
                    TranscriptionRequest(audio_path=wav),
                    get_profile("balanced"),
                )

    def test_cli_rejects_missing_runtime_files_before_launch(self) -> None:
        runner = _CliRunner({})
        transcriber = WhisperCppCliTranscriber(
            backend="whisper_cpp_cpu",
            executable=Path("missing-cli.exe"),
            models={"balanced": Path("missing-model.bin"), "quality": Path("missing-model.bin")},
            vad_model=None,
            threads=12,
            flash_attn=False,
            runner=runner,
        )

        with self.assertRaisesRegex(RuntimeError, "whisper-cli missing"):
            transcriber.transcribe_wav(
                Path("missing.wav"),
                TranscriptionRequest(audio_path=Path("missing.wav")),
                get_profile("balanced"),
            )
        self.assertEqual(runner.calls, [])


if __name__ == "__main__":
    unittest.main()
