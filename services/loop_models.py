"""Shared data objects for the verified-loop seam."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SovereigntyDecision:
    data_class: str
    egress_allowed: bool
    model: str

    def as_dict(self) -> dict[str, Any]:
        return {"egress_allowed": self.egress_allowed, "model": self.model}


@dataclass(frozen=True)
class RouteDecision:
    is_executable: bool
    reason: str
    template_id: str | None = None
    params: dict[str, str] = field(default_factory=dict)
    risk_level: str = "R1"
    extra_forbidden: tuple[str, ...] = ()

    def allowed_scope(self) -> list[dict[str, Any]]:
        if not self.is_executable or not self.template_id:
            return []
        return [{"template_id": self.template_id, "params": dict(self.params)}]
