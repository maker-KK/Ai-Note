"""Canonical hashing for Work Order approval binding."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


HASH_FRONTMATTER_FIELDS = (
    "run_id",
    "source",
    "source_ref",
    "title",
    "risk_level",
    "data_class",
    "allowed_scope",
    "forbidden",
    "done_criteria",
    "brakes",
    "sovereignty",
)


def normalize_body(body: str) -> str:
    text = (body or "").replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return ("\n".join(lines) + "\n") if lines else ""


def canonical_payload(frontmatter: Mapping[str, Any], body: str) -> dict[str, Any]:
    payload = {field: frontmatter.get(field) for field in HASH_FRONTMATTER_FIELDS}
    payload["normalized_body"] = normalize_body(body)
    return payload


def content_sha256(frontmatter: Mapping[str, Any], body: str) -> str:
    encoded = json.dumps(
        canonical_payload(frontmatter, body),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
