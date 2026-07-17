from __future__ import annotations

import unittest
from typing import Any

from services.summary_grounding.models import (
    ClaimVerdict,
    GroundedClaim,
    SummaryContext,
    SummaryQuality,
    ValidatedFact,
    ValidatedSynthesis,
    VerificationResult,
)
from services.summary_grounding.renderer import (
    render_grounded_summary,
    render_legacy_summary,
    render_review_summary,
)


TRANSCRIPT_SHA = "a" * 64


def context(**overrides: Any) -> SummaryContext:
    values = {
        "meeting_date": "2026-07-11",
        "participants": ("김대리", "박과장"),
        "project_hint": "회의록자동화",
        "prior_context": "이전 회의에서 Z안을 논의함",
        "meeting_notes": "현장 메모는 별도 보관",
    }
    values.update(overrides)
    return SummaryContext(**values)


def claim(
    claim_id: str,
    section: str,
    text: str,
    *,
    evidence_ids: tuple[str, ...] = ("E000001",),
    owner_name: str | None = None,
    due_date: str | None = None,
    priority: str | None = None,
) -> GroundedClaim:
    return GroundedClaim(
        claim_id=claim_id,
        section=section,
        text=text,
        evidence_ids=evidence_ids,
        owner_name=owner_name,
        due_date=due_date,
        priority=priority,
    )


def validated_synthesis() -> ValidatedSynthesis:
    return ValidatedSynthesis(
        context=context(),
        transcript_sha256=TRANSCRIPT_SHA,
        one_line_summary=claim(
            "C000001",
            "one_line_summary",
            "A안을 채택하고 견적서 발송을 진행하기로 함",
        ),
        topics=(
            claim("C000002", "topics", "가격 정책을 논의함", evidence_ids=("E000002",)),
        ),
        decisions=(
            claim(
                "C000003",
                "decisions",
                "A안을 채택하기로 함",
                evidence_ids=("E000003",),
            ),
        ),
        actions=(
            claim(
                "C000004",
                "actions",
                "견적서 발송",
                evidence_ids=("E000004",),
                owner_name="김대리",
                due_date="2026-07-12",
                priority="높음",
            ),
        ),
        next_agenda=(
            claim(
                "C000005",
                "next_agenda",
                "B안 리스크 검토",
                evidence_ids=("E000005",),
            ),
        ),
        model_markdown="# FORGED MODEL MARKDOWN\n\n원문 모델 마크다운",
    )


def passing_quality() -> SummaryQuality:
    return SummaryQuality(
        enabled=True,
        schema_version="summary-quality-v1",
        gate_passed=True,
        gate_reasons=(),
        reference_closure=1.0,
        evidence_coverage=1.0,
        critical_citation_coverage=1.0,
        model_assisted_support_precision=1.0,
        critical_model_assisted_precision=1.0,
        invalid_reference_count=0,
        excluded_fact_count=0,
        unsupported_action_count=0,
        contradiction_count=0,
        abstention_count=0,
        latencies_ms={"total": 123},
    )


def failing_quality(*reasons: str) -> SummaryQuality:
    return SummaryQuality(
        enabled=True,
        schema_version="summary-quality-v1",
        gate_passed=False,
        gate_reasons=tuple(reasons),
        reference_closure=1.0,
        evidence_coverage=0.8,
        critical_citation_coverage=0.8,
        model_assisted_support_precision=0.8,
        critical_model_assisted_precision=0.0,
        invalid_reference_count=0,
        excluded_fact_count=1,
        unsupported_action_count=1,
        contradiction_count=0,
        abstention_count=1,
        latencies_ms={"total": 123},
    )


def verified_fact(
    fact_id: str,
    category: str,
    statement: str,
    *,
    evidence_ids: tuple[str, ...] = ("E000001",),
) -> ValidatedFact:
    return ValidatedFact(
        fact_id=fact_id,
        source_fact_ids=(fact_id,),
        category=category,
        statement=statement,
        evidence_ids=evidence_ids,
        supporting_quote=statement,
    )


class SummaryRendererTests(unittest.TestCase):
    def test_grounded_renderer_reconstructs_passing_summary_from_supported_claims(self) -> None:
        synthesis = validated_synthesis()
        unsupported_action = claim(
            "C000006",
            "actions",
            "RAW_UNSAFE unsupported action",
            evidence_ids=("E000006",),
            owner_name="attacker",
        )
        claims = (
            synthesis.one_line_summary,
            *synthesis.topics,
            *synthesis.decisions,
            *synthesis.actions,
            unsupported_action,
            *synthesis.next_agenda,
        )
        verification = VerificationResult(
            verdicts=tuple(
                ClaimVerdict(
                    claim_id=grounded_claim.claim_id,
                    verdict=(
                        "unsupported"
                        if grounded_claim.claim_id == unsupported_action.claim_id
                        else "supported"
                    ),
                    evidence_ids=grounded_claim.evidence_ids,
                    reason="test",
                )
                for grounded_claim in claims
            )
        )

        summary = render_grounded_summary(
            context=synthesis.context,
            transcript_sha256=synthesis.transcript_sha256,
            quality=passing_quality(),
            claims=claims,
            verification=verification,
            validated_facts=(),
        )

        self.assertEqual(
            [item["task"] for item in summary["action_items"]],
            ["견적서 발송"],
        )
        self.assertNotIn("RAW_UNSAFE", repr(summary))

    def test_renderer_derives_golden_legacy_dict_from_validated_claims(self) -> None:
        summary = render_legacy_summary(validated_synthesis(), passing_quality())

        self.assertEqual(
            summary,
            {
                "meeting": {
                    "title": "회의록자동화 회의록",
                    "date": "2026-07-11",
                    "duration_minutes": None,
                    "meeting_type": "내부",
                    "project": "회의록자동화",
                    "participants": ["김대리", "박과장"],
                    "one_line_summary": "A안을 채택하고 견적서 발송을 진행하기로 함",
                    "decisions_text": "A안을 채택하기로 함",
                },
                "page_body_markdown": (
                    "## 한 줄 요약\n\n"
                    "A안을 채택하고 견적서 발송을 진행하기로 함\n\n"
                    "---\n\n"
                    "## 주요 논의 내용\n\n"
                    "- 가격 정책을 논의함\n\n"
                    "---\n\n"
                    "## 결정 사항\n\n"
                    "1. A안을 채택하기로 함\n\n"
                    "---\n\n"
                    "## Action Items\n\n"
                    "- [ ] 견적서 발송 — 담당: 김대리, 기한: 2026-07-12, 우선순위: 높음\n\n"
                    "---\n\n"
                    "## 다음 회의 안건\n\n"
                    "- B안 리스크 검토\n"
                ),
                "action_items": [
                    {
                        "task": "견적서 발송",
                        "owner_name": "김대리",
                        "due_date": "2026-07-12",
                        "priority": "높음",
                        "description": "",
                    }
                ],
                "meta": {
                    "low_confidence_sections": [],
                    "unclear_speakers": False,
                    "recommended_status": "완료",
                    "generation_notes": "summary-quality-v1 gate_passed=true",
                },
                "summary_quality": passing_quality().as_dict(),
            },
        )

    def test_renderer_ignores_model_sent_markdown(self) -> None:
        summary = render_legacy_summary(validated_synthesis(), passing_quality())

        self.assertNotIn("FORGED MODEL MARKDOWN", summary["page_body_markdown"])
        self.assertNotIn("원문 모델 마크다운", summary["page_body_markdown"])

    def test_gate_failure_forces_review_status_and_no_actions(self) -> None:
        summary = render_review_summary(
            context(),
            failing_quality("critical_precision_below_minimum"),
            (
                verified_fact("F000001", "decision", "A안을 채택하기로 함"),
            ),
        )

        self.assertEqual(summary["meta"]["recommended_status"], "재정리필요")
        self.assertEqual(summary["action_items"], [])
        self.assertIn("자동 검토 기준을 통과하지 못했습니다", summary["page_body_markdown"])
        self.assertIn("A안을 채택하기로 함", summary["page_body_markdown"])

    def test_review_summary_renders_only_verified_subset(self) -> None:
        summary = render_review_summary(
            context(),
            failing_quality("support_precision_below_minimum"),
            (
                verified_fact("F000001", "decision", "A안을 채택하기로 함"),
            ),
        )

        self.assertIn("A안을 채택하기로 함", summary["page_body_markdown"])
        self.assertNotIn("견적서 발송", summary["page_body_markdown"])
        self.assertEqual(summary["meeting"]["decisions_text"], "A안을 채택하기로 함")
        self.assertEqual(summary["action_items"], [])

    def test_legacy_renderer_direct_failure_returns_zero_action_review_summary(self) -> None:
        summary = render_legacy_summary(
            validated_synthesis(),
            failing_quality("verification_fail_closed"),
        )

        self.assertEqual(summary["meta"]["recommended_status"], "재정리필요")
        self.assertEqual(summary["action_items"], [])
        self.assertIn("자동 검토 기준을 통과하지 못했습니다", summary["page_body_markdown"])
        self.assertNotIn("## Action Items", summary["page_body_markdown"])
        self.assertNotIn("견적서 발송", summary["page_body_markdown"])


if __name__ == "__main__":
    unittest.main()
