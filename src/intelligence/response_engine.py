"""Configurable Email Response Engine (Allow / Flag / Quarantine)."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import RISK_ALLOW_MAX, RISK_FLAG_MAX


@dataclass
class ResponseDecision:
    action: str
    severity: str
    rationale: str


class EmailResponseEngine:
    """Maps 0-100 risk score to Allow, Flag, or Quarantine action."""

    def __init__(
        self,
        allow_max: float = RISK_ALLOW_MAX,
        flag_max: float = RISK_FLAG_MAX,
    ) -> None:
        if not (0 <= allow_max < flag_max < 100):
            raise ValueError("Thresholds must satisfy 0 <= allow_max < flag_max < 100.")
        self.allow_max = allow_max
        self.flag_max = flag_max

    def decide(self, risk_score: float) -> ResponseDecision:
        score = float(risk_score)
        if score <= self.allow_max:
            return ResponseDecision(
                action="allow",
                severity="low",
                rationale=f"Risk score {score:.1f} <= {self.allow_max:.0f}: deliver to inbox.",
            )
        if score <= self.flag_max:
            return ResponseDecision(
                action="flag",
                severity="medium",
                rationale=f"Risk score {score:.1f} in ({self.allow_max:.0f}, {self.flag_max:.0f}]: route for SOC analyst review.",
            )
        return ResponseDecision(
            action="quarantine",
            severity="high",
            rationale=f"Risk score {score:.1f} > {self.flag_max:.0f}: block and quarantine immediately.",
        )


def decide_action(
    risk_score: float,
    allow_max: float = RISK_ALLOW_MAX,
    flag_max: float = RISK_FLAG_MAX,
) -> str:
    """Return lowercase action string: 'allow', 'flag', or 'quarantine'."""
    return EmailResponseEngine(allow_max=allow_max, flag_max=flag_max).decide(risk_score).action
