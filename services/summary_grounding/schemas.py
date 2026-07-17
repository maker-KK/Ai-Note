"""Strict JSON Schemas for grounded summary Codex responses."""

from __future__ import annotations

from typing import Any


def _strict_object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }


def _string_array(pattern: str | None = None) -> dict[str, Any]:
    item_schema: dict[str, Any] = {"type": "string"}
    if pattern:
        item_schema["pattern"] = pattern
    return {"type": "array", "items": item_schema}


EVIDENCE_ID = "^E[0-9]{6}$"
CLAIM_ID = "^C[0-9]{6}$"


_PROVENANCE_SCHEMA = _strict_object(
    {
        "source": {
            "type": "string",
            "enum": ["evidence", "trusted_context", "absent"],
        },
        "derivation": {
            "type": "string",
            "enum": ["direct", "meeting_date_relative", "none"],
        },
        "evidence_ids": _string_array(EVIDENCE_ID),
        "trusted_context_fields": _string_array(),
    }
)


_CLAIM_SCHEMA = _strict_object(
    {
        "claim_id": {"type": "string", "pattern": CLAIM_ID},
        "text": {"type": "string"},
        "evidence_ids": _string_array(EVIDENCE_ID),
    }
)


_ACTION_CLAIM_SCHEMA = _strict_object(
    {
        "claim_id": {"type": "string", "pattern": CLAIM_ID},
        "task": {"type": "string"},
        "owner_name": {"type": ["string", "null"]},
        "due_date": {"type": ["string", "null"], "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
        "priority": {
            "type": ["string", "null"],
            "enum": ["높음", "중간", "낮음", None],
        },
        "evidence_ids": _string_array(EVIDENCE_ID),
    }
)


FACT_EXTRACTION_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GroundedFactExtraction",
    **_strict_object(
        {
            "schema_version": {"type": "string", "const": "grounded-facts-v1"},
            "transcript_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
            "chunk_index": {"type": "integer", "minimum": 1},
            "facts": {
                "type": "array",
                "items": _strict_object(
                    {
                        "fact_id": {"type": "string", "pattern": "^F[0-9]{6}$"},
                        "chunk_index": {"type": "integer", "minimum": 1},
                        "fact_index": {"type": "integer", "minimum": 1},
                        "category": {
                            "type": "string",
                            "enum": [
                                "context",
                                "discussion",
                                "decision",
                                "action",
                                "next_agenda",
                            ],
                        },
                        "statement": {"type": "string"},
                        "evidence_ids": _string_array(EVIDENCE_ID),
                        "supporting_quote": {"type": "string"},
                        "owner_name": {"type": ["string", "null"]},
                        "due_date": {
                            "type": ["string", "null"],
                            "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
                        },
                        "priority": {
                            "type": ["string", "null"],
                            "enum": ["높음", "중간", "낮음", None],
                        },
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "owner_provenance": _PROVENANCE_SCHEMA,
                        "due_date_provenance": _PROVENANCE_SCHEMA,
                    }
                ),
            },
        }
    ),
}


GROUNDED_SYNTHESIS_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GroundedSynthesis",
    **_strict_object(
        {
            "schema_version": {"type": "string", "const": "grounded-synthesis-v1"},
            "trusted_meeting_metadata": _strict_object(
                {
                    "meeting_date": {
                        "type": "string",
                        "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
                    },
                    "participants": _string_array(),
                    "project_hint": {"type": ["string", "null"]},
                    "transcript_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                }
            ),
            "one_line_summary": _CLAIM_SCHEMA,
            "topics": {"type": "array", "items": _CLAIM_SCHEMA},
            "decisions": {"type": "array", "items": _CLAIM_SCHEMA},
            "actions": {"type": "array", "items": _ACTION_CLAIM_SCHEMA},
            "next_agenda": {"type": "array", "items": _CLAIM_SCHEMA},
            "abstentions": {"type": "array", "items": _CLAIM_SCHEMA},
        }
    ),
}


CLAIM_VERIFICATION_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ClaimVerification",
    **_strict_object(
        {
            "schema_version": {"type": "string", "const": "claim-verification-v1"},
            "verdicts": {
                "type": "array",
                "items": _strict_object(
                    {
                        "claim_id": {"type": "string", "pattern": CLAIM_ID},
                        "verdict": {
                            "type": "string",
                            "enum": [
                                "supported",
                                "unsupported",
                                "contradicted",
                                "abstain",
                            ],
                        },
                        "evidence_ids": _string_array(EVIDENCE_ID),
                        "rationale": {"type": "string"},
                    }
                ),
            },
        }
    ),
}
