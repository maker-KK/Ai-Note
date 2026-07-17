from __future__ import annotations

import unittest
from pathlib import Path


class TranscriptionUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )

    def test_process_submission_includes_backward_compatible_transcription_fields(self) -> None:
        self.assertIn('name="transcriptionProfile" value="fast"', self.html)
        self.assertIn('name="transcriptionProfile" value="balanced" checked', self.html)
        self.assertIn('name="transcriptionProfile" value="quality"', self.html)
        self.assertIn('id="enhanceAudio"', self.html)
        self.assertIn('fd.append("audio_profile", audioProfile)', self.html)
        self.assertIn('fd.append("transcription_profile", transcriptionProfile)', self.html)
        self.assertIn('fd.append("enhance_audio",', self.html)

    def test_status_and_benchmark_controls_use_existing_api_contracts(self) -> None:
        self.assertIn('id="transcriptionBadge"', self.html)
        self.assertIn('id="lastTranscriptionMetric"', self.html)
        self.assertIn('id="benchmarkBtn"', self.html)
        self.assertIn('fetch("/api/transcription/status"', self.html)
        self.assertIn('fetch("/api/transcription/benchmark"', self.html)
        self.assertIn('new EventSource(`/api/status/${jobId}`)', self.html)
        self.assertIn('"preparing_loop"', self.html)


if __name__ == "__main__":
    unittest.main()
