from __future__ import annotations

import os
import socket
import tempfile
import unittest
from pathlib import Path

from dotenv import load_dotenv

from services.transcription.config import TranscriptionConfig
from services.transcription.hardware import detect_hardware, thread_candidates
from services.transcription.preprocess import AudioPreprocessor
from services.transcription.profiles import get_profile
from services.transcription.server_manager import WhisperServerManager
from services.transcription.types import TranscriptionRequest
from services.transcription.whisper_cpp_cli import WhisperCppCliTranscriber
from services.transcription.whisper_cpp_server import WhisperCppServerTranscriber


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@unittest.skipUnless(
    os.environ.get("RUN_WHISPER_INTEGRATION_TESTS") == "1",
    "set RUN_WHISPER_INTEGRATION_TESTS=1 to run real whisper.cpp tests",
)
class WhisperIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        cls.config = TranscriptionConfig.from_env(PROJECT_ROOT)
        audio_value = os.environ.get("WHISPER_INTEGRATION_AUDIO", "").strip()
        if not audio_value:
            raise unittest.SkipTest("WHISPER_INTEGRATION_AUDIO is required")
        cls.audio_path = Path(audio_value).expanduser().resolve()
        if not cls.audio_path.exists():
            raise unittest.SkipTest("WHISPER_INTEGRATION_AUDIO does not exist")
        if not cls.config.balanced_model.exists():
            raise unittest.SkipTest("balanced Whisper model is missing")
        cls.hardware = detect_hardware()

    def _preprocessor(self, temp_root: Path) -> AudioPreprocessor:
        return AudioPreprocessor(
            ffmpeg_exe=self.config.ffmpeg_exe,
            ffprobe_exe=self.config.ffprobe_exe,
            temp_root=temp_root,
        )

    def _request(self) -> TranscriptionRequest:
        return TranscriptionRequest(
            audio_path=self.audio_path,
            language="ko",
            audio_profile="integration",
            transcription_profile="balanced",
        )

    def test_cpu_cli_returns_nonempty_korean_sample(self) -> None:
        if not self.config.cpu_cli.exists():
            self.skipTest("CPU whisper-cli is missing")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            backend = WhisperCppCliTranscriber(
                backend="whisper_cpp_cpu",
                executable=self.config.cpu_cli,
                models={
                    "balanced": self.config.balanced_model,
                    "quality": self.config.quality_model,
                },
                vad_model=self.config.vad_model if self.config.vad_model.exists() else None,
                threads=thread_candidates(
                    self.hardware.physical_cores,
                    self.hardware.logical_cores,
                )[-1],
                flash_attn=False,
                no_gpu=True,
                temp_root=root_path,
                timeout_sec=min(self.config.request_timeout_sec, 600),
            )
            with self._preprocessor(root_path).prepare(
                self.audio_path,
                enhance_audio=False,
            ) as prepared:
                self.assertGreaterEqual(prepared.duration_sec, 20.0)
                result = backend.transcribe_wav(
                    prepared.path,
                    self._request(),
                    get_profile("balanced"),
                )

            self.assertTrue(result.text.strip())
            self.assertTrue(result.segments)

    def test_cpu_server_reuses_model_and_recovers_after_forced_exit(self) -> None:
        if not self.config.cpu_server.exists():
            self.skipTest("CPU whisper-server is missing")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            manager = WhisperServerManager(
                host="127.0.0.1",
                port=_free_local_port(),
                start_timeout_sec=max(30, self.config.server_start_timeout_sec),
                stop_timeout_sec=self.config.server_stop_timeout_sec,
                log_path=root_path / "cpu-server.log",
            )
            backend = WhisperCppServerTranscriber(
                backend="whisper_cpp_cpu",
                manager=manager,
                executable=self.config.cpu_server,
                models={
                    "balanced": self.config.balanced_model,
                    "quality": self.config.quality_model,
                },
                vad_model=self.config.vad_model if self.config.vad_model.exists() else None,
                threads=thread_candidates(
                    self.hardware.physical_cores,
                    self.hardware.logical_cores,
                )[-1],
                flash_attn=False,
                request_timeout_sec=min(self.config.request_timeout_sec, 600),
            )
            try:
                with self._preprocessor(root_path).prepare(
                    self.audio_path,
                    enhance_audio=False,
                ) as prepared:
                    first = backend.transcribe_wav(
                        prepared.path,
                        self._request(),
                        get_profile("balanced"),
                    )
                    second = backend.transcribe_wav(
                        prepared.path,
                        self._request(),
                        get_profile("balanced"),
                    )
                    self.assertFalse(second.cold_start)
                    self.assertEqual(first.text, second.text)

                    process = manager._process
                    self.assertIsNotNone(process)
                    process.kill()
                    process.wait(timeout=10)
                    recovered = backend.transcribe_wav(
                        prepared.path,
                        self._request(),
                        get_profile("balanced"),
                    )

                self.assertTrue(recovered.cold_start)
                self.assertEqual(first.text, recovered.text)
            finally:
                backend.shutdown()

    def test_vulkan_server_smoke_when_available(self) -> None:
        if not self.config.vulkan_server.exists():
            self.skipTest("Vulkan whisper-server is missing")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            manager = WhisperServerManager(
                host="127.0.0.1",
                port=_free_local_port(),
                start_timeout_sec=max(30, self.config.server_start_timeout_sec),
                stop_timeout_sec=self.config.server_stop_timeout_sec,
                log_path=root_path / "vulkan-server.log",
            )
            backend = WhisperCppServerTranscriber(
                backend="whisper_cpp_vulkan",
                manager=manager,
                executable=self.config.vulkan_server,
                models={
                    "balanced": self.config.balanced_model,
                    "quality": self.config.quality_model,
                },
                vad_model=self.config.vad_model if self.config.vad_model.exists() else None,
                threads=max(1, self.hardware.logical_cores),
                flash_attn=True,
                request_timeout_sec=min(self.config.request_timeout_sec, 600),
            )
            try:
                with self._preprocessor(root_path).prepare(
                    self.audio_path,
                    enhance_audio=False,
                ) as prepared:
                    result = backend.transcribe_wav(
                        prepared.path,
                        self._request(),
                        get_profile("balanced"),
                    )
                self.assertTrue(result.text.strip())
                self.assertTrue(result.segments)
            finally:
                backend.shutdown()


if __name__ == "__main__":
    unittest.main()
