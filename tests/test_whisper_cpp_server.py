from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from services.transcription.profiles import get_profile
from services.transcription.types import TranscriptionRequest
from services.transcription.whisper_cpp_server import WhisperCppServerTranscriber


class _FakeManager:
    def __init__(self, *, cold_start: bool = False) -> None:
        self.cold_start = cold_start
        self.specs: list[object] = []

    @property
    def inference_url(self) -> str:
        return "http://127.0.0.1:8766/inference"

    def ensure_running(self, spec: object) -> bool:
        self.specs.append(spec)
        return self.cold_start


class _InferenceClient:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.calls: list[tuple[str, Path, dict[str, str], float]] = []

    def infer(
        self,
        url: str,
        wav_path: Path,
        fields: dict[str, str],
        timeout_sec: float,
    ) -> dict[str, object]:
        self.calls.append((url, wav_path, fields, timeout_sec))
        return self.payload


class _BlockingInferenceClient(_InferenceClient):
    def __init__(self, payload: dict[str, object]) -> None:
        super().__init__(payload)
        self.first_entered = threading.Event()
        self.release_first = threading.Event()

    def infer(
        self,
        url: str,
        wav_path: Path,
        fields: dict[str, str],
        timeout_sec: float,
    ) -> dict[str, object]:
        self.calls.append((url, wav_path, fields, timeout_sec))
        if len(self.calls) == 1:
            self.first_entered.set()
            if not self.release_first.wait(timeout=2):
                raise TimeoutError("test did not release first inference")
        return self.payload


class WhisperCppServerTests(unittest.TestCase):
    def test_server_reuses_manager_and_requests_verbose_json_without_token_words(self) -> None:
        payload = {
            "duration": 3.0,
            "text": " 첫 문장 둘째 문장",
            "segments": [
                {"start": 0.0, "end": 1.2, "text": " 첫 문장"},
                {"start": 1.2, "end": 3.0, "text": " 둘째 문장"},
            ],
        }
        manager = _FakeManager(cold_start=True)
        client = _InferenceClient(payload)
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable = root_path / "server.exe"
            model = root_path / "turbo.bin"
            vad = root_path / "vad.bin"
            wav = root_path / "meeting.wav"
            for path in (executable, model, vad, wav):
                path.write_bytes(b"x")
            transcriber = WhisperCppServerTranscriber(
                backend="whisper_cpp_vulkan",
                manager=manager,
                executable=executable,
                models={"balanced": model, "quality": model},
                vad_model=vad,
                threads=16,
                flash_attn=True,
                client=client,
                clock=iter([100.0, 101.5, 105.5]).__next__,
                request_timeout_sec=600,
            )
            request = TranscriptionRequest(
                audio_path=wav,
                language="ko",
                initial_prompt="제품명",
            )

            result = transcriber.transcribe_wav(wav, request, get_profile("balanced"))

            self.assertEqual(len(manager.specs), 1)
            url, sent_wav, fields, timeout = client.calls[0]
            self.assertEqual(url, "http://127.0.0.1:8766/inference")
            self.assertEqual(sent_wav, wav.resolve())
            self.assertEqual(fields["response_format"], "verbose_json")
            self.assertEqual(fields["token_timestamps"], "false")
            self.assertEqual(fields["no_language_probabilities"], "true")
            self.assertEqual(fields["max_context"], "0")
            self.assertEqual(fields["prompt"], "제품명")
            self.assertEqual(timeout, 600)
            self.assertEqual(result.text, "첫 문장 둘째 문장")
            self.assertEqual(result.segments[0]["end"], 1.2)
            self.assertEqual(result.inference_sec, 4.0)
            self.assertTrue(result.cold_start)
            self.assertEqual(result.cold_start_sec, 1.5)

    def test_server_rejects_incomplete_json(self) -> None:
        manager = _FakeManager()
        client = _InferenceClient({"text": "missing segments"})
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable = root_path / "server.exe"
            model = root_path / "model.bin"
            wav = root_path / "audio.wav"
            for path in (executable, model, wav):
                path.write_bytes(b"x")
            transcriber = WhisperCppServerTranscriber(
                backend="whisper_cpp_cpu",
                manager=manager,
                executable=executable,
                models={"balanced": model, "quality": model},
                vad_model=None,
                threads=12,
                flash_attn=False,
                client=client,
            )

            with self.assertRaisesRegex(RuntimeError, "missing segments"):
                transcriber.transcribe_wav(
                    wav,
                    TranscriptionRequest(audio_path=wav),
                    get_profile("balanced"),
                )

    def test_requests_are_serialized_across_server_profile_lifecycle(self) -> None:
        payload = {
            "segments": [{"start": 0.0, "end": 1.0, "text": "회의"}],
        }
        manager = _FakeManager()
        client = _BlockingInferenceClient(payload)
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable = root_path / "server.exe"
            model = root_path / "model.bin"
            wav = root_path / "audio.wav"
            for path in (executable, model, wav):
                path.write_bytes(b"x")
            transcriber = WhisperCppServerTranscriber(
                backend="whisper_cpp_cpu",
                manager=manager,
                executable=executable,
                models={"balanced": model, "quality": model},
                vad_model=None,
                threads=8,
                flash_attn=False,
                client=client,
            )
            request = TranscriptionRequest(audio_path=wav)
            errors: list[BaseException] = []

            def run() -> None:
                try:
                    transcriber.transcribe_wav(wav, request, get_profile("balanced"))
                except BaseException as exc:  # pragma: no cover - asserted below
                    errors.append(exc)

            first = threading.Thread(target=run)
            second = threading.Thread(target=run)
            first.start()
            self.assertTrue(client.first_entered.wait(timeout=1))
            second.start()
            time.sleep(0.05)
            self.assertEqual(len(client.calls), 1)
            client.release_first.set()
            first.join(timeout=2)
            second.join(timeout=2)

            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(len(client.calls), 2)


if __name__ == "__main__":
    unittest.main()
