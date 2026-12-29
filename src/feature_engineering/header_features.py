"""Email header extraction and spoofing/BEC signal features."""

from __future__ import annotations

import re
from typing import Any

from src.preprocessing.text_cleaner import normalize_spaced_tokens

SUBJECT_RE = re.compile(r"(?:^|\n)\s*subject\s*:\s*([^\n]+)", re.IGNORECASE)
FROM_LINE_RE = re.compile(r"(?:^|\n)\s*from\s*:\s*([^\n]+)", re.IGNORECASE)
REPLY_TO_LINE_RE = re.compile(r"(?:^|\n)\s*reply\s*-?\s*to\s*:\s*([^\n]+)", re.IGNORECASE)
EMAIL_ADDR_RE = re.compile(r"[a-z0-9._%+-]+@([a-z0-9.-]+\.[a-z]{2,})", re.IGNORECASE)
FULL_EMAIL_RE = re.compile(r"([a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})", re.IGNORECASE)

AUTH_FAIL_RE = re.compile(r"\b(?:spf|dkim|dmarc)\s*[=:]\s*(?:fail|softfail|none|temperror|permerror)\b", re.IGNORECASE)
AUTH_PASS_RE = re.compile(r"\b(?:spf|dkim|dmarc)\s*[=:]\s*pass\b", re.IGNORECASE)
EXEC_IMPERSONATION_RE = re.compile(
    r"\b(?:ceo|cfo|coo|cto|president|director|direktur|manajer|manager|executive|vp|vice president|hr department|finance|payroll|accounting)\b",
    re.IGNORECASE,
)


def _extract_email_and_domain(value: str | None) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    normalized = normalize_spaced_tokens(str(value))
    match = FULL_EMAIL_RE.search(normalized)
    if not match:
        return None, None
    addr = match.group(1).lower()[:255]
    domain = addr.split("@", 1)[1][:255]
    return addr, domain


def extract_header_features(
    raw_text: str,
    subject: str | None = None,
    sender: str | None = None,
    reply_to: str | None = None,
) -> dict[str, Any]:
    """Extract header metadata and BEC spoofing indicators from metadata or raw text."""
    text = raw_text or ""
    norm = normalize_spaced_tokens(text)

    if not subject:
        subj_m = SUBJECT_RE.search(norm)
        subject = subj_m.group(1).strip()[:500] if subj_m else None

    if not sender:
        from_m = FROM_LINE_RE.search(norm)
        if from_m:
            addr, _ = _extract_email_and_domain(from_m.group(1))
            sender = addr or from_m.group(1).strip()[:255]

    if not reply_to:
        rt_m = REPLY_TO_LINE_RE.search(norm)
        if rt_m:
            addr, _ = _extract_email_and_domain(rt_m.group(1))
            reply_to = addr or rt_m.group(1).strip()[:255]

    sender_addr, sender_domain = _extract_email_and_domain(sender)
    reply_addr, reply_domain = _extract_email_and_domain(reply_to)

    sender_clean = sender_addr or (sender.lower()[:255] if sender else None)
    reply_clean = reply_addr or (reply_to.lower()[:255] if reply_to else None)

    sender_reply_mismatch = bool(
        sender_domain and reply_domain and sender_domain != reply_domain
    )
    has_auth_fail = bool(AUTH_FAIL_RE.search(norm))
    has_auth_pass = bool(AUTH_PASS_RE.search(norm))
    has_exec_impersonation = bool(EXEC_IMPERSONATION_RE.search(norm))
    has_subject_re_fwd = bool(subject and re.match(r"^\s*(?:re|fwd|fw)\s*:", subject, re.IGNORECASE))

    return {
        "subject": subject,
        "sender": sender_clean,
        "sender_domain": sender_domain,
        "reply_to": reply_clean,
        "reply_to_domain": reply_domain,
        "sender_reply_mismatch": sender_reply_mismatch,
        "has_auth_fail": has_auth_fail,
        "has_auth_pass": has_auth_pass,
        "has_exec_impersonation": has_exec_impersonation,
        "has_subject_re_fwd": has_subject_re_fwd,
    }
