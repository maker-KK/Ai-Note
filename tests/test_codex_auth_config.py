import tempfile
import unittest
from pathlib import Path

from services.codex_auth import repair_invalid_codex_config, repair_invalid_service_tier


class CodexAuthConfigTest(unittest.TestCase):
    def test_repairs_ultra_reasoning_effort_to_xhigh(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.toml"
            config_path.write_text('model_reasoning_effort = "ultra"\n', encoding="utf-8")

            repaired = repair_invalid_codex_config(config_path)

            self.assertTrue(repaired)
            self.assertIn('model_reasoning_effort = "xhigh"', config_path.read_text(encoding="utf-8"))

    def test_repairs_priority_service_tier_to_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.toml"
            config_path.write_text('model = "gpt-5.5"\nservice_tier = "priority"\n', encoding="utf-8")

            repaired = repair_invalid_service_tier(config_path)

            self.assertTrue(repaired)
            self.assertIn('service_tier = "fast"', config_path.read_text(encoding="utf-8"))

    def test_leaves_valid_service_tier_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.toml"
            original = 'model = "gpt-5.5"\nservice_tier = "flex"\n'
            config_path.write_text(original, encoding="utf-8")

            repaired = repair_invalid_service_tier(config_path)

            self.assertFalse(repaired)
            self.assertEqual(original, config_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
