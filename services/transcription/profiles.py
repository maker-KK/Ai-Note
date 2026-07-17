"""Stable user-facing transcription profiles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptionProfile:
    name: str
    model_key: str
    beam_size: int
    best_of: int
    no_fallback: bool


_PROFILES = {
    "fast": TranscriptionProfile(
        name="fast",
        model_key="balanced",
        beam_size=1,
        best_of=1,
        no_fallback=True,
    ),
    "balanced": TranscriptionProfile(
        name="balanced",
        model_key="balanced",
        beam_size=1,
        best_of=1,
        no_fallback=False,
    ),
    "quality": TranscriptionProfile(
        name="quality",
        model_key="quality",
        beam_size=5,
        best_of=5,
        no_fallback=False,
    ),
}


def get_profile(name: str) -> TranscriptionProfile:
    normalized = (name or "balanced").strip().lower()
    try:
        return _PROFILES[normalized]
    except KeyError as exc:
        raise ValueError(f"unsupported transcription profile: {name}") from exc
