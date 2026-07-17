from __future__ import annotations

import unittest
from pathlib import Path


class WindowsScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.scripts = cls.root / "scripts" / "windows"

    def _read(self, name: str) -> str:
        return (self.scripts / name).read_text(encoding="utf-8")

    def test_required_windows_scripts_exist(self) -> None:
        self.assertTrue((self.scripts / "build_whisper.ps1").exists())
        self.assertTrue((self.scripts / "download_models.ps1").exists())
        self.assertTrue((self.scripts / "diagnose_hardware.ps1").exists())
        self.assertTrue((self.scripts / "benchmark_transcription.ps1").exists())

    def test_build_is_pinned_and_validates_both_cpu_executables(self) -> None:
        script = self._read("build_whisper.ps1")
        self.assertIn("fc674574ca27cac59a15e5b22a09b9d9ad62aafe", script)
        self.assertIn("GGML_NATIVE=ON", script)
        self.assertIn("GGML_VULKAN=ON", script)
        self.assertIn("git apply", script)
        self.assertIn("patch_sha256", script)
        self.assertIn("Get-FileHash", script)
        self.assertIn('whisper-cli.exe" -h', script)
        self.assertIn('whisper-server.exe" -h', script)
        self.assertIn("AVX2", script)
        self.assertIn("FMA", script)
        self.assertIn("vulkan-smoke.log", script)
        self.assertIn("samples\\jfk.wav", script)
        self.assertIn("ggml-large-v3-turbo-q5_0.bin", script)
        self.assertIn("CPU smoke inputs are required", script)
        self.assertNotIn("CPU audio smoke test skipped", script)

    def test_diagnostics_use_cim_and_benchmark_wraps_python_module(self) -> None:
        diagnostics = self._read("diagnose_hardware.ps1")
        benchmark = self._read("benchmark_transcription.ps1")
        self.assertIn("Get-CimInstance Win32_Processor", diagnostics)
        self.assertIn("Get-CimInstance Win32_VideoController", diagnostics)
        self.assertNotIn("wmic", diagnostics.casefold())
        self.assertIn("Get-FileHash", diagnostics)
        self.assertIn("sha256", diagnostics)
        self.assertIn("-m scripts.benchmark_transcription", benchmark)

    def test_model_downloads_are_hashed_and_server_patch_is_versioned(self) -> None:
        downloads = self._read("download_models.ps1")
        server_patch = (
            self.root
            / "third_party"
            / "whisper.cpp"
            / "patches"
            / "ai-note-persistent-server.patch"
        ).read_text(encoding="utf-8")
        self.assertIn("ggml-large-v3-turbo-q5_0.bin", downloads)
        self.assertIn("ggml-large-v3.bin", downloads)
        self.assertIn("ggml-silero-v6.2.0.bin", downloads)
        self.assertIn("Get-FileHash", downloads)
        self.assertIn("ExpectedSha256", downloads)
        self.assertIn("checksum mismatch", downloads)
        self.assertIn("state->decoders[0].rng", server_patch)
        self.assertIn("token_timestamps", server_patch)


if __name__ == "__main__":
    unittest.main()
