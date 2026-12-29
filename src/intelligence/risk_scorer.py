"""Weighted multi-signal phishing/BEC risk scoring (0-100 scale)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RiskAssessment:
    """Breakdown of total 0-100 risk score and contributing signals."""

    risk_score: float
    model_component: float
    url_component: float
    header_component: float
    attachment_component: float
    campaign_component: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RiskScorer:
    """Combines model probability with URL, header, attachment, and campaign intelligence."""

    def __init__(
        self,
        model_weight: float = 55.0,
        url_weight: float = 15.0,
        header_weight: float = 15.0,
        attachment_weight: float = 10.0,
        campaign_weight: float = 5.0,
    ) -> None:
        self.model_weight = model_weight
        self.url_weight = url_weight
        self.header_weight = header_weight
        self.attachment_weight = attachment_weight
        self.campaign_weight = campaign_weight

    def score(
        self,
        phishing_prob: float,
        features: dict[str, Any],
        campaign_match: dict[str, Any] | None = None,
    ) -> RiskAssessment:
        """Compute bounded [0, 100] risk score and human-readable risk reasons."""
        prob = max(0.0, min(1.0, float(phishing_prob)))
        reasons: list[str] = []

        # 1. Model probability component (0..55)
        model_comp = prob * self.model_weight
        if prob >= 0.75:
            reasons.append(f"High classifier phishing probability ({prob:.2%})")
        elif prob >= 0.45:
            reasons.append(f"Moderate classifier phishing probability ({prob:.2%})")

        # 2. URL signal component (0..15)
        url_signal = 0.0
        if features.get("has_ip_url"):
            url_signal += 0.45
            reasons.append("Contains IP-based URL")
        if features.get("has_shortened_url"):
            url_signal += 0.30
            reasons.append("Contains shortened URL")
        if features.get("has_at_in_url"):
            url_signal += 0.35
            reasons.append("Contains '@' obfuscation inside URL")
        if features.get("has_suspicious_tld"):
            url_signal += 0.30
            reasons.append("URL uses high-risk TLD")
        if int(features.get("max_subdomains", 0)) >= 3:
            url_signal += 0.25
            reasons.append("Excessive URL subdomains detected")
        if int(features.get("num_urls", 0)) >= 3:
            url_signal += 0.15
        url_comp = min(1.0, url_signal) * self.url_weight

        # 3. Header / BEC cues component (0..15)
        header_signal = 0.0
        if features.get("sender_reply_mismatch"):
            header_signal += 0.50
            reasons.append("Sender and Reply-To domain mismatch")
        if features.get("has_auth_fail"):
            header_signal += 0.45
            reasons.append("SPF/DKIM/DMARC failure indicator")
        if features.get("has_urgent_words"):
            header_signal += 0.25
            reasons.append("Urgency or pressure language detected")
        if features.get("has_bec_keywords"):
            header_signal += 0.25
            reasons.append("Financial/wire-transfer BEC terminology detected")
        if features.get("has_exec_impersonation"):
            header_signal += 0.20
        header_comp = min(1.0, header_signal) * self.header_weight

        # 4. Attachment risk component (0..10)
        attach_signal = 0.0
        if features.get("has_double_extension"):
            attach_signal += 0.80
            reasons.append("Suspicious double-extension attachment")
        elif features.get("risky_attachment"):
            attach_signal += 0.65
            reasons.append("High-risk attachment file type")
        elif int(features.get("num_attachments", 0)) > 0:
            attach_signal += 0.15
        attach_comp = min(1.0, attach_signal) * self.attachment_weight

        # 5. Active campaign similarity component (0..5)
        campaign_comp = 0.0
        if campaign_match is not None:
            sim = max(0.0, min(1.0, float(campaign_match.get("similarity", 0.0))))
            campaign_comp = sim * self.campaign_weight
            reasons.append(
                f"Matches active campaign {campaign_match.get('campaign_name')} (sim={sim:.2f})"
            )

        # Ensure high-confidence ML phishing predictions can still cross quarantine threshold
        # even when metadata/headers are absent in body-only emails.
        raw_total = model_comp + url_comp + header_comp + attach_comp + campaign_comp
        if prob >= 0.85:
            raw_total = max(raw_total, prob * 88.0)
        elif prob >= 0.65:
            raw_total = max(raw_total, prob * 72.0)

        total = round(min(100.0, max(0.0, raw_total)), 2)

        return RiskAssessment(
            risk_score=total,
            model_component=round(model_comp, 2),
            url_component=round(url_comp, 2),
            header_component=round(header_comp, 2),
            attachment_component=round(attach_comp, 2),
            campaign_component=round(campaign_comp, 2),
            reasons=reasons,
        )
