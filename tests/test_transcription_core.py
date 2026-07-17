from __future__ import annotations

import unittest
from pathlib import Path

from services.transcription.hardware import thread_candidates
from services.transcription.preprocess import (
    AudioProbe,
    build_ffmpeg_command,
    can_skip_conversion,
)
from services.transcription.profiles import get_profile
from services.transcription.types import (
    TranscriptionMetrics,
    TranscriptionRequest,
    TranscriptionResult,
)


class TranscriptionCoreTests(unittest.TestCase):
    def test_request_defaults_preserve_existing_client_behavior(self) -> None:
        request = TranscriptionRequest(audio_path=Path("meeting.wav"))

        self.assertEqual(request.audio_profile, "upload")
        self.assertEqual(request.transcription_profile, "balanced")
        self.assertFalse(request.enhance_audio)
        self.assertEqual(request.language, "ko")

    def test_profiles_keep_korean_turbo_defaults_and_quality_fallback(self) -> None:
        fast = get_profile("fast")
        balanced = get_profile("balanced")
        quality = get_profile("quality")

        self.assertEqual((fast.beam_size, fast.best_of, fast.no_fallback), (1, 1, True))
        self.assertEqual((balanced.beam_size, balanced.best_of, balanced.no_fallback), (1, 1, False))
        self.assertEqual((quality.beam_size, quality.best_of, quality.no_fallback), (5, 5, False))
        self.assertEqual(fast.model_key, "balanced")
        self.assertEqual(balanced.model_key, "balanced")
        self.assertEqual(quality.model_key, "quality")
        with self.assertRaises(ValueError):
            get_profile("unknown")

    def test_default_ffmpeg_command_has_no_expensive_enhancement_filters(self) -> None:
        command = build_ffmpeg_command(
            Path(r"C:\recordings with spaces\meeting.webm"),
            Path(r"C:\temp with spaces\input.wav"),
            ffmpeg_exe=Path(r"C:\Program Files\ffmpeg\ffmpeg.exe"),
            enhance_audio=False,
        )

        self.assertIsInstance(command, list)
        self.assertIn(r"C:\recordings with spaces\meeting.webm", command)
        self.assertIn(r"C:\temp with spaces\input.wav", command)
        rendered = " ".join(command)
        self.assertNotIn("loudnorm", rendered)
        self.assertNotIn("afftdn", rendered)
        self.assertNotIn("highpass", rendered)
        self.assertIn("-map 0:a:0", rendered)
        self.assertIn("-vn", command)

    def test_enhancement_is_explicit_and_never_uses_loudnorm(self) -> None:
        command = build_ffmpeg_command(
            Path("meeting.m4a"),
            Path("input.wav"),
            ffmpeg_exe=Path("ffmpeg"),
            enhance_audio=True,
        )

        rendered = " ".join(command)
        self.assertIn("highpass=f=200,afftdn=nf=-25", rendered)
        self.assertNotIn("loudnorm", rendered)

    def test_pcm16_mono_16khz_wav_skips_conversion_without_enhancement(self) -> None:
        probe = AudioProbe(
            duration_sec=12.5,
            codec_name="pcm_s16le",
            sample_rate=16000,
            channels=1,
            format_name="wav",
        )

        self.assertTrue(can_skip_conversion(Path("meeting.wav"), probe, enhance_audio=False))
        self.assertFalse(can_skip_conversion(Path("meeting.wav"), probe, enhance_audio=True))
        self.assertFalse(can_skip_conversion(Path("meeting.mp3"), probe, enhance_audio=False))

    def test_thread_candidates_cover_safe_physical_core_range(self) -> None:
        self.assertEqual(thread_candidates(8, 16), [4, 7, 8, 10])
        self.assertEqual(thread_candidates(1, 1), [1])

    def test_metrics_use_original_audio_duration_for_rtf(self) -> None:
        metrics = TranscriptionMetrics.create(
            backend="whisper_cpp_vulkan",
            model="large-v3-turbo",
            threads=16,
            audio_duration_sec=300.0,
            preprocess_sec=1.5,
            inference_sec=30.0,
            cold_start=False,
        )

        self.assertAlmostEqual(metrics.total_sec, 31.5)
        self.assertAlmostEqual(metrics.rtf, 0.105)

    def test_result_dict_keeps_legacy_keys_and_adds_metrics(self) -> None:
        metrics = TranscriptionMetrics.create(
            backend="whisper_cpp_cpu",
            model="large-v3-turbo",
            threads=12,
            audio_duration_sec=10.0,
            preprocess_sec=1.0,
            inference_sec=4.0,
        )
        result = TranscriptionResult(
            text="회의 내용",
            segments=[{"start": 0.0, "end": 1.0, "text": "회의 내용"}],
            duration=10.0,
            metrics=metrics,
        )

        payload = result.to_dict()
        self.assertEqual(payload["text"], "회의 내용")
        self.assertEqual(payload["duration"], 10.0)
        self.assertEqual(payload["segments"][0]["start"], 0.0)
        self.assertEqual(payload["metrics"]["backend"], "whisper_cpp_cpu")


if __name__ == "__main__":
    unittest.main()
