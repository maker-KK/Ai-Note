"""Local deterministic data-class routing for loop drafts."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from services.loop_models import SovereigntyDecision


DATA_CLASSES = {"public", "internal", "confidential"}

DEFAULT_CONFIDENTIAL_TERMS = (
    "confidential",
    "secret",
    "api key",
    "token",
    "password",
    "credential",
    "contract",
    "대외비",
    "비밀",
    "계약",
    "비밀번호",
    "토큰",
)

DEFAULT_INTERNAL_TERMS = ("internal", "private", "staff only", "사내", "내부")


def normalize_data_class(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in DATA_CLASSES else "confidential"


def _metadata_text(meeting_meta: Mapping[str, Any] | None) -> str:
    if not meeting_meta:
        return ""
    ignored = {"transcript", "raw_transcript", "full_transcript", "prompt", "response"}
    parts: list[str] = []
    for key, value in meeting_meta.items():
        if str(key).lower() in ignored:
            continue
        if isinstance(value, (str, int, float, bool)):
            parts.append(str(value))
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            parts.extend(str(item) for item in value if isinstance(item, (str, int, float, bool)))
    return " ".join(parts)


def classify_sensitivity(meeting_meta: Mapping[str, Any] | None = None) -> str:
    explicit = None
    if meeting_meta:
        explicit = meeting_meta.get("data_class") or meeting_meta.get("sensitivity")
    if explicit:
        return normalize_data_class(explicit)

    configured = tuple(
        term.strip().lower()
        for term in os.environ.get("SOVEREIGNTY_DENYLIST", "").split(",")
        if term.strip()
    )
    haystack = _metadata_text(meeting_meta).lower()
    if any(term and term in haystack for term in DEFAULT_CONFIDENTIAL_TERMS + configured):
        return "confidential"
    if any(term in haystack for term in DEFAULT_INTERNAL_TERMS):
        return "internal"
    return "public"


def route_sovereignty(data_class: str) -> SovereigntyDecision:
    normalized = normalize_data_class(data_class)
    if normalized == "public":
        return SovereigntyDecision(
            data_class="public",
            egress_allowed=True,
            model=os.environ.get("CLOUD_MODEL", "codex"),
        )
    return SovereigntyDecision(
        data_class=normalized,
        egress_allowed=False,
        model=os.environ.get("LOCAL_MODEL", "local-model"),
    )
