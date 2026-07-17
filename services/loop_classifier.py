"""Conservative machine-executable classifier for action_items."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from services.loop_models import RouteDecision


MACHINE_OWNER_TOKENS = {"", "ai", "bot", "automation", "codex", "loop", "system", "자동화", "시스템"}

SHELL_OR_INJECTION_PATTERNS = (
    r"\bcmd\s*:",
    r"\brm\s+-rf\b",
    r"\bcurl\b.+\|\s*(?:sh|bash)",
    r"\bpowershell\b.+-enc",
    r"`",
    r"\$\(",
    r";\s*(?:rm|del|curl|wget|git|ssh)\b",
)

HIGH_RISK_TERMS = (
    "deploy",
    "production",
    "prod",
    "customer",
    "payment",
    "credential",
    "secret",
    "token",
    "password",
    "git push",
    "send email",
    "delete",
    "drop database",
    "배포",
    "운영",
    "고객",
    "결제",
    "비밀번호",
    "삭제",
)

TEMPLATE_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("build_report", ("report", "metrics", "리포트", "보고서", "지표"), "report_id"),
    ("create_document", ("document", "markdown", "note", "doc", "문서", "파일", "노트"), "document_id"),
    ("update_structured_data", ("spreadsheet", "csv", "json", "table", "데이터", "표", "시트"), "dataset_id"),
    ("draft_pull_request", ("pull request", "pr draft", "pr 초안"), "branch_hint"),
    ("run_registered_check", ("test", "lint", "check", "검사", "테스트"), "check_id"),
)


def _field(action_item: Mapping[str, Any], *names: str) -> str:
    for name in names:
        value = action_item.get(name)
        if value is not None:
            return str(value).strip()
    return ""


def _slug(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9가-힣_-]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:60] or fallback


def _low_confidence(action_item: Mapping[str, Any], meta: Mapping[str, Any] | None) -> bool:
    if not meta:
        return False
    task = _field(action_item, "task", "title").lower()
    owner = _field(action_item, "owner_name", "owner").lower()
    low_sections = [str(item).lower() for item in meta.get("low_confidence_sections", [])]
    unclear_speakers = [str(item).lower() for item in meta.get("unclear_speakers", [])]
    return any(section and section in task for section in low_sections) or owner in unclear_speakers


def classify_machine_executable(
    action_item: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
) -> RouteDecision:
    task = _field(action_item, "task", "title")
    description = _field(action_item, "description", "details")
    owner = _field(action_item, "owner_name", "owner")
    combined = f"{task}\n{description}".lower()

    if not task:
        return RouteDecision(False, "missing-task")
    if owner and owner.strip().lower() not in MACHINE_OWNER_TOKENS:
        return RouteDecision(False, "human-owner")
    if _low_confidence(action_item, meta):
        return RouteDecision(False, "low-confidence")
    if any(re.search(pattern, combined, flags=re.IGNORECASE) for pattern in SHELL_OR_INJECTION_PATTERNS):
        return RouteDecision(False, "free-form-command-blocked")
    if any(term in combined for term in HIGH_RISK_TERMS):
        return RouteDecision(False, "high-risk-human-gate-required", risk_level="R2")

    for template_id, keywords, param_name in TEMPLATE_RULES:
        if any(keyword in combined for keyword in keywords):
            return RouteDecision(
                True,
                "matched-registered-template",
                template_id=template_id,
                params={param_name: _slug(task, template_id)},
                risk_level="R1",
                extra_forbidden=("cmd:*", "egress:*", "path:.env*", "path:**/.env*"),
            )

    return RouteDecision(False, "no-registered-template")
