from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.app_config import AppConfig
from services.summary_grounding.config import SummaryGroundingConfig


class SummaryGroundingConfigTests(unittest.TestCase):
    def test_defaults_are_disabled_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            cfg = SummaryGroundingConfig.from_env(Path(root), env={})

        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.max_workers, 4)
        self.assertEqual(cfg.min_evidence_coverage, 0.90)
        self.assertEqual(cfg.min_critical_precision, 0.95)
        self.assertTrue(cfg.require_zero_contradictions)
        self.assertEqual(cfg.evidence_dir, (Path(root) / "logs" / "summary_evidence").resolve())

    def test_rejects_out_of_range_values(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "SUMMARY_GROUNDING_MAX_WORKERS"):
                SummaryGroundingConfig.from_env(
                    Path(root),
                    env={"SUMMARY_GROUNDING_MAX_WORKERS": "5"},
                )
            with self.assertRaisesRegex(ValueError, "SUMMARY_MIN_EVIDENCE_COVERAGE"):
                SummaryGroundingConfig.from_env(
                    Path(root),
                    env={"SUMMARY_MIN_EVIDENCE_COVERAGE": "1.01"},
                )
            with self.assertRaisesRegex(ValueError, "SUMMARY_MIN_CRITICAL_PRECISION"):
                SummaryGroundingConfig.from_env(
                    Path(root),
                    env={"SUMMARY_MIN_CRITICAL_PRECISION": "-0.01"},
                )

    def test_rejects_nan_and_infinite_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            for name, value in (
                ("SUMMARY_MIN_EVIDENCE_COVERAGE", "NaN"),
                ("SUMMARY_MIN_EVIDENCE_COVERAGE", "Infinity"),
                ("SUMMARY_MIN_CRITICAL_PRECISION", "-Infinity"),
            ):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        SummaryGroundingConfig.from_env(Path(root), env={name: value})

    def test_rejects_invalid_boolean_and_worker_values(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            for name in (
                "SUMMARY_GROUNDING_ENABLED",
                "SUMMARY_REQUIRE_ZERO_CONTRADICTIONS",
            ):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, name):
                        SummaryGroundingConfig.from_env(Path(root), env={name: "maybe"})

            with self.assertRaisesRegex(ValueError, "SUMMARY_GROUNDING_MAX_WORKERS"):
                SummaryGroundingConfig.from_env(
                    Path(root),
                    env={"SUMMARY_GROUNDING_MAX_WORKERS": "two"},
                )

    def test_parses_enabled_flags_and_relative_evidence_dir(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            cfg = SummaryGroundingConfig.from_env(
                Path(root),
                env={
                    "SUMMARY_GROUNDING_ENABLED": "yes",
                    "SUMMARY_GROUNDING_MAX_WORKERS": "2",
                    "SUMMARY_MIN_EVIDENCE_COVERAGE": "0.75",
                    "SUMMARY_MIN_CRITICAL_PRECISION": "0.8",
                    "SUMMARY_REQUIRE_ZERO_CONTRADICTIONS": "off",
                    "SUMMARY_EVIDENCE_DIR": "custom\\evidence",
                },
            )

        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.max_workers, 2)
        self.assertEqual(cfg.min_evidence_coverage, 0.75)
        self.assertEqual(cfg.min_critical_precision, 0.8)
        self.assertFalse(cfg.require_zero_contradictions)
        self.assertEqual(cfg.evidence_dir, (Path(root) / "custom" / "evidence").resolve())

    def test_app_config_constructs_summary_grounding_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            env = {
                "USERPROFILE": str(Path(root) / "home"),
                "LOCALAPPDATA": str(Path(root) / "local_app_data"),
            }
            with patch.dict(os.environ, env, clear=True):
                cfg = AppConfig.from_env(Path(root))

        self.assertIsNotNone(cfg.summary_grounding)
        self.assertFalse(cfg.summary_grounding.enabled)

    def test_app_config_direct_construction_keeps_summary_grounding_optional(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            cfg = AppConfig(
                upload_dir=Path(root) / "uploads",
                static_dir=Path(root) / "static",
                max_file_mb=500,
            )

        self.assertIsNone(cfg.summary_grounding)


if __name__ == "__main__":
    unittest.main()
