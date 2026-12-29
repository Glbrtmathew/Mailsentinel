"""URL extraction and phishing URL intelligence features."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

from src.preprocessing.text_cleaner import normalize_spaced_tokens

URL_EXTRACT_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+",
    re.IGNORECASE,
)

SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "adf.ly",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
    "tiny.cc",
    "rebrand.ly",
}

SUSPICIOUS_TLDS = {
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "pw",
    "click",
    "zip",
    "mov",
    "work",
    "support",
    "review",
    "country",
    "stream",
    "download",
    "loan",
    "win",
    "bid",
}


def _clean_url_token(url: str) -> str:
    url = url.strip().rstrip(".,;:!?\"'")
    if url.lower().startswith("www."):
        url = "http://" + url
    return url


def _is_ip_host(host: str) -> bool:
    clean = host.split(":")[0].strip("[]")
    try:
        ipaddress.ip_address(clean)
        return True
    except ValueError:
        return False


def extract_urls_from_text(
    raw_text: str,
    explicit_urls: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract and parse unique URLs from raw text and optional explicit URLs field."""
    candidates: list[str] = []
    if explicit_urls:
        if isinstance(explicit_urls, list):
            candidates.extend(str(u) for u in explicit_urls if u)
        elif isinstance(explicit_urls, str):
            candidates.extend(re.split(r"[\s,;]+", explicit_urls.strip()))

    norm = normalize_spaced_tokens(raw_text or "")
    candidates.extend(URL_EXTRACT_RE.findall(norm))

    seen: set[str] = set()
    parsed_urls: list[dict[str, Any]] = []
    for raw_u in candidates:
        u = _clean_url_token(raw_u)
        if not u or u in seen:
            continue
        seen.add(u)
        try:
            parsed = urlparse(u)
            host = (parsed.netloc or "").split("@")[-1].split(":")[0].lower()
        except Exception:
            host = ""
        if not host or "." not in host:
            continue
        parts = [p for p in host.split(".") if p]
        is_ip = _is_ip_host(host)
        num_subdomains = 0 if is_ip else max(0, len(parts) - 2)
        tld = "" if is_ip or not parts else parts[-1]
        is_shortened = host in SHORTENER_DOMAINS
        has_at_symbol = "@" in u
        has_suspicious_tld = tld in SUSPICIOUS_TLDS

        parsed_urls.append(
            {
                "url": u[:2000],
                "domain": host[:255],
                "url_length": len(u),
                "num_subdomains": num_subdomains,
                "is_ip_based": is_ip,
                "is_shortened": is_shortened,
                "has_at_symbol": has_at_symbol,
                "has_suspicious_tld": has_suspicious_tld,
                "num_hyphens": host.count("-"),
                "num_digits": sum(c.isdigit() for c in u),
            }
        )
    return parsed_urls


def extract_url_features(
    raw_text: str,
    explicit_urls: str | list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute aggregated email-level URL features plus per-URL records."""
    urls = extract_urls_from_text(raw_text, explicit_urls=explicit_urls)
    if not urls:
        return (
            {
                "num_urls": 0,
                "unique_url_domains": 0,
                "max_url_length": 0,
                "max_subdomains": 0,
                "has_ip_url": False,
                "has_shortened_url": False,
                "has_at_in_url": False,
                "has_suspicious_tld": False,
                "max_domain_hyphens": 0,
            },
            [],
        )

    return (
        {
            "num_urls": len(urls),
            "unique_url_domains": len({u["domain"] for u in urls}),
            "max_url_length": max(u["url_length"] for u in urls),
            "max_subdomains": max(u["num_subdomains"] for u in urls),
            "has_ip_url": any(u["is_ip_based"] for u in urls),
            "has_shortened_url": any(u["is_shortened"] for u in urls),
            "has_at_in_url": any(u["has_at_symbol"] for u in urls),
            "has_suspicious_tld": any(u["has_suspicious_tld"] for u in urls),
            "max_domain_hyphens": max(u["num_hyphens"] for u in urls),
        },
        urls,
    )
