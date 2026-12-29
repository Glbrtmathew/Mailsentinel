"""Lexical, urgency, and BEC financial keyword feature extraction."""

from __future__ import annotations

import re
from typing import Any

URGENT_KEYWORDS = (
    "urgent",
    "immediately",
    "asap",
    "action required",
    "verify your account",
    "suspended",
    "unauthorized",
    "expire",
    "deadline",
    "confirm now",
    "security alert",
    "reset password",
    "click here",
    "segera",
    "darurat",
    "verifikasi",
    "diblokir",
    "jatuh tempo",
)

BEC_FINANCIAL_KEYWORDS = (
    "wire transfer",
    "bank account",
    "routing number",
    "iban",
    "swift",
    "invoice",
    "payment",
    "remittance",
    "gift card",
    "payroll",
    "direct deposit",
    "updated bank",
    "rekening",
    "pembayaran",
    "tagihan",
    "transfer dana",
)

URGENT_PATTERN = re.compile(
    "|".join(re.escape(k) for k in URGENT_KEYWORDS),
    re.IGNORECASE,
)
BEC_PATTERN = re.compile(
    "|".join(re.escape(k) for k in BEC_FINANCIAL_KEYWORDS),
    re.IGNORECASE,
)


def extract_text_features(raw_text: str, clean_text: str | None = None) -> dict[str, Any]:
    """Compute structural and psychological-cue features from email text."""
    raw = raw_text or ""
    cleaned = clean_text if clean_text is not None else raw
    words = cleaned.split()
    text_len = len(raw)
    alpha_chars = sum(1 for c in raw if c.isalpha())
    upper_chars = sum(1 for c in raw if c.isupper())
    digit_chars = sum(1 for c in raw if c.isdigit())

    urgent_matches = URGENT_PATTERN.findall(raw)
    bec_matches = BEC_PATTERN.findall(raw)

    return {
        "text_length": text_len,
        "word_count": len(words),
        "num_exclamation": raw.count("!"),
        "num_question": raw.count("?"),
        "uppercase_ratio": round(upper_chars / alpha_chars, 4) if alpha_chars > 0 else 0.0,
        "digit_ratio": round(digit_chars / text_len, 4) if text_len > 0 else 0.0,
        "has_urgent_words": len(urgent_matches) > 0,
        "urgent_word_count": len(urgent_matches),
        "has_bec_keywords": len(bec_matches) > 0,
        "bec_keyword_count": len(bec_matches),
        "has_html_tags": bool(re.search(r"<(?:html|body|a|div|table|form|script)\b", raw, re.IGNORECASE)),
    }
