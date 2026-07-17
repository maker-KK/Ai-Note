"""Deterministic legacy summary rendering from validated structures."""

from __future__ import annotations

from typing import Sequence

from services.summary_grounding.models import (
    GroundedClaim,
    SummaryContext,
    SummaryQuality,
    ValidatedFact,
    ValidatedSynthesis,
    VerificationResult,
)


def _project(context: SummaryContext) -> str:
    return context.project_hint or "기타"


def _title(context: SummaryContext) -> str:
    return f"{_project(context)} 회의록"


def _summary_text(synthesis: ValidatedSynthesis) -> str:
    return synthesis.one_line_summary.text if synthesis.one_line_summary else ""


def _decisions_text(decisions: Sequence[GroundedClaim]) -> str:
    return "\n".join(claim.text for claim in decisions)


def _format_action_line(claim: GroundedClaim) -> str:
    owner = claim.owner_name or "미정"
    due_date = claim.due_date or "미정"
    priority = claim.priority or "중간"
    return (
        f"- [ ] {claim.text} — 담당: {owner}, "
        f"기한: {due_date}, 우선순위: {priority}"
    )


def _bullet_lines(claims: Sequence[GroundedClaim]) -> str:
    if not claims:
        return "- 없음"
    return "\n".join(f"- {claim.text}" for claim in claims)


def _numbered_lines(claims: Sequence[GroundedClaim], empty_text: str) -> str:
    if not claims:
        return empty_text
    return "\n".join(
        f"{index}. {claim.text}" for index, claim in enumerate(claims, start=1)
    )


def _action_lines(actions: Sequence[GroundedClaim]) -> str:
    if not actions:
        return "- 없음"
    return "\n".join(_format_action_line(action) for action in actions)


def _page_body_markdown(synthesis: ValidatedSynthesis) -> str:
    return (
        "## 한 줄 요약\n\n"
        f"{_summary_text(synthesis)}\n\n"
        "---\n\n"
        "## 주요 논의 내용\n\n"
        f"{_bullet_lines(synthesis.topics)}\n\n"
        "---\n\n"
        "## 결정 사항\n\n"
        f"{_numbered_lines(synthesis.decisions, '이 회의에서는 확정된 결정이 없음')}\n\n"
        "---\n\n"
        "## Action Items\n\n"
        f"{_action_lines(synthesis.actions)}\n\n"
        "---\n\n"
        "## 다음 회의 안건\n\n"
        f"{_bullet_lines(synthesis.next_agenda)}\n"
    )


def _quality_notes(quality: SummaryQuality) -> str:
    passed = str(quality.gate_passed).lower()
    return f"{quality.schema_version} gate_passed={passed}"


def _meta(quality: SummaryQuality) -> dict[str, object]:
    return {
        "low_confidence_sections": list(quality.gate_reasons),
        "unclear_speakers": False,
        "recommended_status": "완료" if quality.gate_passed else "재정리필요",
        "generation_notes": _quality_notes(quality),
    }


def _meeting(
    context: SummaryContext,
    *,
    one_line_summary: str,
    decisions_text: str,
) -> dict[str, object]:
    return {
        "title": _title(context),
        "date": context.meeting_date,
        "duration_minutes": None,
        "meeting_type": "내부",
        "project": _project(context),
        "participants": list(context.participants),
        "one_line_summary": one_line_summary,
        "decisions_text": decisions_text,
    }


def _validated_synthesis(
    context: SummaryContext,
    transcript_sha256: str,
    claims: Sequence[GroundedClaim],
) -> ValidatedSynthesis:
    by_section: dict[str, list[GroundedClaim]] = {}
    for claim in claims:
        by_section.setdefault(claim.section, []).append(claim)
    one_line_claims = by_section.get("one_line_summary", [])
    return ValidatedSynthesis(
        context=context,
        transcript_sha256=transcript_sha256,
        one_line_summary=one_line_claims[0] if one_line_claims else None,
        topics=tuple(by_section.get("topics", [])),
        decisions=tuple(by_section.get("decisions", [])),
        actions=tuple(by_section.get("actions", [])),
        next_agenda=tuple(by_section.get("next_agenda", [])),
        abstentions=tuple(by_section.get("abstentions", [])),
    )


def render_legacy_summary(
    synthesis: ValidatedSynthesis,
    quality: SummaryQuality,
) -> dict[str, object]:
    if not quality.gate_passed:
        return render_review_summary(synthesis.context, quality)

    decisions_text = _decisions_text(synthesis.decisions)
    return {
        "meeting": _meeting(
            synthesis.context,
            one_line_summary=_summary_text(synthesis),
            decisions_text=decisions_text,
        ),
        "page_body_markdown": _page_body_markdown(synthesis),
        "action_items": [
            {
                "task": action.text,
                "owner_name": action.owner_name,
                "due_date": action.due_date,
                "priority": action.priority or "중간",
                "description": "",
            }
            for action in synthesis.actions
        ],
        "meta": _meta(quality),
        "summary_quality": quality.as_dict(),
    }


def _facts_by_category(
    verified_facts: Sequence[ValidatedFact],
    category: str,
) -> tuple[ValidatedFact, ...]:
    return tuple(fact for fact in verified_facts if fact.category == category)


def _fact_bullets(facts: Sequence[ValidatedFact]) -> str:
    if not facts:
        return "- 없음"
    return "\n".join(f"- {fact.statement}" for fact in facts)


def render_review_summary(
    context: SummaryContext,
    quality: SummaryQuality,
    verified_facts: Sequence[ValidatedFact] = (),
) -> dict[str, object]:
    discussions = _facts_by_category(verified_facts, "discussion")
    decisions = _facts_by_category(verified_facts, "decision")
    actions = _facts_by_category(verified_facts, "action")
    next_agenda = _facts_by_category(verified_facts, "next_agenda")
    decisions_text = "\n".join(fact.statement for fact in decisions)
    reasons = ", ".join(quality.gate_reasons) or "unknown"
    page_body = (
        "## 자동 검토 필요\n\n"
        "자동 검토 기준을 통과하지 못했습니다. 원문 확인 후 재정리하십시오.\n\n"
        f"- 실패 사유: {reasons}\n\n"
        "---\n\n"
        "## 검증된 논의 내용\n\n"
        f"{_fact_bullets(discussions)}\n\n"
        "---\n\n"
        "## 검증된 결정 사항\n\n"
        f"{_fact_bullets(decisions)}\n\n"
        "---\n\n"
        "## 검증된 Action 후보\n\n"
        f"{_fact_bullets(actions)}\n\n"
        "---\n\n"
        "## 검증된 다음 회의 안건\n\n"
        f"{_fact_bullets(next_agenda)}\n"
    )
    return {
        "meeting": _meeting(
            context,
            one_line_summary="자동 검토 기준을 통과하지 못했습니다",
            decisions_text=decisions_text,
        ),
        "page_body_markdown": page_body,
        "action_items": [],
        "meta": _meta(quality),
        "summary_quality": quality.as_dict(),
    }


def render_grounded_summary(
    *,
    context: SummaryContext,
    transcript_sha256: str,
    quality: SummaryQuality,
    claims: Sequence[GroundedClaim],
    verification: VerificationResult,
    validated_facts: Sequence[ValidatedFact],
) -> dict[str, object]:
    """Render a canonical summary from closed, verified grounded structures."""

    if not quality.gate_passed:
        return render_review_summary(context, quality, validated_facts)

    supported_claim_ids = frozenset(verification.supported_claim_ids)
    supported_claims = tuple(
        claim for claim in claims if claim.claim_id in supported_claim_ids
    )
    synthesis = _validated_synthesis(
        context,
        transcript_sha256,
        supported_claims,
    )
    return render_legacy_summary(synthesis, quality)
