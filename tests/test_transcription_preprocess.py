from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from services.transcription.preprocess import AudioPreprocessor, probe_audio


class _FakeRunner:
    def __init__(
        self,
        probe_payload: dict[str, object],
        *later_probe_payloads: dict[str, object],
    ) -> None:
        self.probe_payloads = [probe_payload, *later_probe_payloads]
        self.probe_index = 0
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, kwargs))
        if "ffprobe" in Path(command[0]).name.lower():
            payload = self.probe_payloads[
                min(self.probe_index, len(self.probe_payloads) - 1)
            ]
            self.probe_index += 1
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")
        Path(command[-1]).write_bytes(b"RIFF")
        return subprocess.CompletedProcess(command, 0, "", "")


def _probe_payload(*, codec: str = "aac", rate: int = 48000, channels: int = 2) -> dict[str, object]:
    return {
        "format": {"duration": "123.456", "format_name": "mov,mp4,m4a"},
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": codec,
                "sample_rate": str(rate),
                "channels": channels,
            }
        ],
    }


class AudioPreprocessorTests(unittest.TestCase):
    def test_probe_uses_structured_ffprobe_output_and_safe_argv(self) -> None:
        runner = _FakeRunner(_probe_payload())
        source = Path(r"C:\recordings with spaces\meeting.m4a")

        probe = probe_audio(
            source,
            ffprobe_exe=Path(r"C:\Program Files\ffmpeg\ffprobe.exe"),
            runner=runner,
        )

        command, kwargs = runner.calls[0]
        self.assertEqual(probe.duration_sec, 123.456)
        self.assertEqual(probe.sample_rate, 48000)
        self.assertEqual(probe.channels, 2)
        self.assertIn(str(source), command)
        self.assertNotIn("shell", kwargs)
        self.assertEqual(kwargs["timeout"], 60)

    def test_prepare_converts_into_local_temp_and_always_cleans_it(self) -> None:
        runner = _FakeRunner(_probe_payload())
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            source = root_path / "meeting.m4a"
            source.write_bytes(b"audio")
            temp_root = root_path / "local-temp"
            preprocessor = AudioPreprocessor(
                ffmpeg_exe=Path("ffmpeg"),
                ffprobe_exe=Path("ffprobe"),
                temp_root=temp_root,
                runner=runner,
            )

            with preprocessor.prepare(source, enhance_audio=False) as prepared:
                converted = prepared.path
                self.assertTrue(converted.exists())
                self.assertEqual(prepared.duration_sec, 123.456)
                self.assertTrue(prepared.converted)
                self.assertTrue(converted.is_relative_to(temp_root))

            self.assertFalse(converted.exists())
            ffmpeg_call = runner.calls[1]
            self.assertNotIn("shell", ffmpeg_call[1])

    def test_prepare_recovers_missing_webm_duration_from_converted_wav(self) -> None:
        runner = _FakeRunner(
            {
                "format": {"format_name": "matroska,webm"},
                "streams": [
                    {
                        "codec_type": "audio",
                        "codec_name": "opus",
                        "sample_rate": "48000",
                        "channels": 1,
                    }
                ],
            },
            {
                "format": {"duration": "138.299", "format_name": "wav"},
                "streams": [
                    {
                        "codec_type": "audio",
                        "codec_name": "pcm_s16le",
                        "sample_rate": "16000",
                        "channels": 1,
                    }
                ],
            },
        )
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            source = root_path / "browser-recording.webm"
            source.write_bytes(b"webm")
            preprocessor = AudioPreprocessor(
                ffmpeg_exe=Path("ffmpeg"),
                ffprobe_exe=Path("ffprobe"),
                temp_root=root_path / "temp",
                runner=runner,
            )

            try:
                with preprocessor.prepare(source, enhance_audio=False) as prepared:
                    self.assertTrue(prepared.converted)
                    self.assertEqual(prepared.duration_sec, 138.299)
            except RuntimeError as exc:
                self.fail(f"browser WebM duration recovery failed: {exc}")

            self.assertEqual(
                [Path(call[0][0]).name for call in runner.calls],
                ["ffprobe", "ffmpeg", "ffprobe"],
            )

    def test_prepare_skips_already_compatible_wav(self) -> None:
        runner = _FakeRunner(
            {
                "format": {"duration": "42", "format_name": "wav"},
                "streams": [
                    {
                        "codec_type": "audio",
                        "codec_name": "pcm_s16le",
                        "sample_rate": "16000",
                        "channels": 1,
                    }
                ],
            }
        )
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "meeting.wav"
            source.write_bytes(b"RIFF")
            preprocessor = AudioPreprocessor(
                ffmpeg_exe=Path("ffmpeg"),
                ffprobe_exe=Path("ffprobe"),
                temp_root=Path(root) / "temp",
                runner=runner,
            )

            with preprocessor.prepare(source, enhance_audio=False) as prepared:
                self.assertEqual(prepared.path, source.resolve())
                self.assertFalse(prepared.converted)

            self.assertEqual(len(runner.calls), 1)


if __name__ == "__main__":
    unittest.main()
