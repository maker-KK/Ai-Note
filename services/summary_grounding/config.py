"""Validated settings for grounded summary checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


@dataclass(frozen=True)
class SummaryGroundingConfig:
    enabled: bool
    max_workers: int
    min_evidence_coverage: float
    min_critical_precision: float
    require_zero_contradictions: bool
    evidence_dir: Path

    @classmethod
    def from_env(
        cls,
        project_root: Path,
        *,
        env: Mapping[str, str] | None = None,
    ) -> "SummaryGroundingConfig":
        values = os.environ if env is None else env
        root = project_root.expanduser().resolve()
        max_workers = _env_int(values, "SUMMARY_GROUNDING_MAX_WORKERS", 4)
        evidence_coverage = _env_float(values, "SUMMARY_MIN_EVIDENCE_COVERAGE", 0.90)
        critical_precision = _env_float(values, "SUMMARY_MIN_CRITICAL_PRECISION", 0.95)

        if not 1 <= max_workers <= 4:
            raise ValueError("SUMMARY_GROUNDING_MAX_WORKERS must be between 1 and 4")
        if not 0.0 <= evidence_coverage <= 1.0:
            raise ValueError("SUMMARY_MIN_EVIDENCE_COVERAGE must be between 0 and 1")
        if not 0.0 <= critical_precision <= 1.0:
            raise ValueError("SUMMARY_MIN_CRITICAL_PRECISION must be between 0 and 1")

        raw_dir = Path(
            values.get("SUMMARY_EVIDENCE_DIR") or root / "logs" / "summary_evidence"
        )
        evidence_dir = raw_dir if raw_dir.is_absolute() else root / raw_dir

        return cls(
            enabled=_env_bool(values, "SUMMARY_GROUNDING_ENABLED", False),
            max_workers=max_workers,
            min_evidence_coverage=evidence_coverage,
            min_critical_precision=critical_precision,
            require_zero_contradictions=_env_bool(
                values,
                "SUMMARY_REQUIRE_ZERO_CONTRADICTIONS",
                True,
            ),
            evidence_dir=evidence_dir.resolve(),
        )
