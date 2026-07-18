"""Codex SDK (@openai/codex-sdk) runner for meeting summarization.

Calls the Node helper at services/codex_runner.mjs as a subprocess, which
internally talks to the Codex CLI over JSONL via the SDK. ChatGPT login
session is used — no separate API key required.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from prompts.meeting_summary import SYSTEM_PROMPT, render_user_prompt
from services.models import SummaryResponse

logger = logging.getLogger("whisper-recorder.llm")

_RUNNER = Path(__file__).resolve().parent / "codex_runner.mjs"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CODEX_MODEL = "gpt-5.6-sol"


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.DOTALL)


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    return t.strip()


def _parse_or_retry(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(_strip_fences(text))


def _log_usage(usage: dict[str, Any] | None, response_len: int) -> None:
    if usage:
        logger.info(
            "Codex usage input=%s cached=%s output=%s reasoning=%s response_len=%d",
            usage.get("input_tokens"),
            usage.get("cached_input_tokens"),
            usage.get("output_tokens"),
            usage.get("reasoning_output_tokens"),
            response_len,
        )
    else:
        logger.info("Codex response_len=%d (usage unavailable)", response_len)


def _resolve_node() -> str:
    """Find the Node executable. Allows CODEX_NODE override for non-PATH installs."""
    override = os.environ.get("CODEX_NODE", "").strip()
    if override:
        return override
    found = shutil.which("node")
    if not found:
        raise RuntimeError(
            "Node.js not found on PATH. Install Node 18+ or set CODEX_NODE to the node executable."
        )
    return found


def _call_codex(
    *,
    system_prompt: str,
    user_prompt: str,
    output_schema: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any] | None]:
    payload = {
        "systemPrompt": system_prompt,
        "userPrompt": user_prompt,
        "outputSchema": output_schema,
        "model": (os.environ.get("CODEX_MODEL") or DEFAULT_CODEX_MODEL),
        "workingDirectory": str(_PROJECT_ROOT),
        "modelReasoningEffort": (os.environ.get("CODEX_REASONING_EFFORT") or None),
    }
    node = _resolve_node()
    timeout_s = int(os.environ.get("CODEX_TIMEOUT", "600"))

    proc = subprocess.run(
        [node, str(_RUNNER)],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"codex_runner failed (rc={proc.returncode})\nstderr:\n{(proc.stderr or '')[-2000:]}"
        )

    try:
        envelope = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"codex_runner returned non-JSON stdout: {e}\nstdout:\n{(proc.stdout or '')[-1000:]}"
        )

    return envelope.get("finalResponse") or "", envelope.get("usage")


def generate_structured(
    *,
    system_prompt: str,
    user_prompt: str,
    output_schema: dict[str, Any],
) -> dict[str, Any]:
    """Call Codex SDK with a required structured output schema."""
    if not isinstance(output_schema, dict) or not output_schema:
        raise ValueError("output_schema must be a non-empty dict")

    text, usage = _call_codex(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_schema=output_schema,
    )
    try:
        result = _parse_or_retry(text)
    except json.JSONDecodeError as exc:
        logger.warning("structured JSON parse failed, one retry: %s", exc)
        retry_prompt = (
            user_prompt
            + "\n\nReturn exactly one JSON object matching the provided schema."
        )
        text, usage = _call_codex(
            system_prompt=system_prompt,
            user_prompt=retry_prompt,
            output_schema=output_schema,
        )
        result = _parse_or_retry(text)

    _log_usage(usage, len(text))
    return result


def summarize(
    transcript: str,
    meeting_date: str,
    participants_csv: str = "",
    project_hint: str = "",
    glossary: str = "",
    prior_context: str = "",
    *,
    model: str | None = None,  # kept for signature compatibility; ignored (use CODEX_MODEL env)
) -> dict[str, Any]:
    """Call Codex SDK and parse the JSON response."""
    CHUNK_SIZE = 15000
    OVERLAP = 1000
    
    step = CHUNK_SIZE - OVERLAP
    # Ensure step is positive, just in case
    if step <= 0:
        step = CHUNK_SIZE
    
    chunks = [transcript[i:i+CHUNK_SIZE] for i in range(0, max(1, len(transcript)), step)]
    
    all_responses = []
    output_schema = SummaryResponse.model_json_schema()
    
    logger.info(
        "summarize called. model=%s reasoning=%s chunks=%d",
        os.environ.get("CODEX_MODEL") or DEFAULT_CODEX_MODEL,
        os.environ.get("CODEX_REASONING_EFFORT") or "(default)",
        len(chunks),
    )

    for i, chunk in enumerate(chunks):
        logger.info(f"Processing transcript chunk {i+1}/{len(chunks)} (length: {len(chunk)})")
        user_prompt = render_user_prompt(
            meeting_date=meeting_date,
            participants_csv=participants_csv,
            project_hint=project_hint,
            glossary=glossary,
            prior_context=prior_context,
            transcript=chunk,
        )

        try:
            raw_dict = generate_structured(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                output_schema=output_schema,
            )
            # Pydantic validation
            validated_response = SummaryResponse.model_validate(raw_dict)
            all_responses.append(validated_response)
        except Exception as e:
            logger.error(f"Failed to process chunk {i+1}: {e}")
            if not all_responses and i == len(chunks) - 1:
                # If everything failed, raise
                raise RuntimeError(f"모든 청크 요약에 실패했습니다: {e}")
    
    if not all_responses:
        raise RuntimeError("유효한 요약 결과가 없습니다.")
    
    # Merge responses
    merged = all_responses[0]
    for r in all_responses[1:]:
        # Append action items
        merged.action_items.extend(r.action_items)
        # Merge page body markdown
        merged.page_body_markdown += f"\n\n---\n\n## (이어짐)\n\n{r.page_body_markdown}"
        # Merge decisions
        if r.meeting.decisions_text.strip():
            merged.meeting.decisions_text += f"\n{r.meeting.decisions_text.strip()}"
        # Meta info
        merged.meta.low_confidence_sections.extend(r.meta.low_confidence_sections)
        if r.meta.unclear_speakers:
            merged.meta.unclear_speakers = True
        if r.meta.recommended_status == '재정리필요':
            merged.meta.recommended_status = '재정리필요'
            
    return merged.model_dump()
