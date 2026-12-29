"""Email text cleaning, normalization, hash-based deduplication, and conflict resolution."""

from __future__ import annotations

import hashlib
import html
import re
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from src.config import MIN_WORD_COUNT

# Matches both normal URLs and space-tokenized URLs (e.g., "http : / / www . site . com / path")
SPACED_URL_PROTOCOL_RE = re.compile(r"\b(https?)\s*:\s*/\s*/\s*", re.IGNORECASE)
SPACED_WWW_RE = re.compile(r"\bwww\s*\.\s*", re.IGNORECASE)
SPACED_DOT_DOMAIN_RE = re.compile(
    r"([a-z0-9_-]+)\s*\.\s*(com|net|org|edu|gov|io|co|info|biz|ru|cn|uk|de|id|tk|ml|ga|cf|gq|xyz|top|pw|click|zip)\b",
    re.IGNORECASE,
)
SPACED_EMAIL_RE = re.compile(
    r"\b([a-z0-9._%+-]+)\s*@\s*([a-z0-9.-]+(?:\s*\.\s*[a-z]{2,})+)",
    re.IGNORECASE,
)

URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()]+",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
CURRENCY_NUM_RE = re.compile(r"(?:[$€£¥]|rp\.?|idr|usd)\s*\d+(?:[.,]\d+)*|\b\d+(?:[.,:/-]\d+)*\b", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_spaced_tokens(text: str) -> str:
    """Rejoin common space-separated URLs, domains, and emails in tokenized corpora."""
    if not text:
        return ""
    s = text
    lower = s.lower()
    if "http" in lower or "www" in lower:
        s = SPACED_URL_PROTOCOL_RE.sub(lambda m: f"{m.group(1).lower()}://", s)
        s = SPACED_WWW_RE.sub("www.", s)
        if "http://" in s.lower() or "https://" in s.lower():
            s = re.sub(
                r"(https?://[^\s\n]*?)\s+([./?=&#_-])\s+([^\s\n]+)",
                r"\1\2\3",
                s,
                flags=re.IGNORECASE,
            )
            for _ in range(3):
                updated = re.sub(
                    r"(https?://[a-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+)\s*([./?=&#_-])\s*([a-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+)",
                    r"\1\2\3",
                    s,
                    flags=re.IGNORECASE,
                )
                if updated == s:
                    break
                s = updated
    if "@" in s:
        s = SPACED_EMAIL_RE.sub(
            lambda m: f"{m.group(1)}@{re.sub(r'\s*\.\s*', '.', m.group(2))}",
            s,
        )
    if "." in s:
        s = SPACED_DOT_DOMAIN_RE.sub(r"\1.\2", s)
    return s


def strip_html(text: str) -> str:
    """Strip HTML tags and unescape entities cleanly."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    if "<" in unescaped and re.search(r"</?[a-zA-Z][^>]*>", unescaped):
        soup = BeautifulSoup(unescaped, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(separator=" ")
    return unescaped


def clean_text(text: str, replace_entities: bool = True) -> str:
    """Normalize email text for NLP: lowercase, strip HTML, tokenize URL/email/numbers, normalize spaces."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)
    s = strip_html(text)
    s = normalize_spaced_tokens(s)
    s = s.lower()
    if replace_entities:
        s = URL_RE.sub(" <url> ", s)
        s = EMAIL_RE.sub(" <email> ", s)
        s = CURRENCY_NUM_RE.sub(" <num> ", s)
    s = re.sub(r"[^\w\s<>]", " ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def compute_text_hash(text: str) -> str:
    """Compute SHA-256 hex digest for deduplication."""
    normalized = WHITESPACE_RE.sub(" ", (text or "").strip().lower())
    return hashlib.sha256(normalized.encode("utf-8", errors="ignore")).hexdigest()


def is_short_email(text: str, min_words: int = MIN_WORD_COUNT) -> bool:
    """Flag short/low-information emails below word threshold."""
    words = [w for w in (text or "").split() if w not in {"<url>", "<email>", "<num>"}]
    return len(words) < min_words


def preprocess_dataframe(
    df: pd.DataFrame,
    min_words: int = MIN_WORD_COUNT,
    drop_short: bool = False,
    drop_inconsistent_clean: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full preprocessing: clean text, compute hash, deduplicate, and flag short emails."""
    work = df.copy()
    work["clean_text"] = work["raw_text"].map(clean_text)
    work["text_hash"] = work["clean_text"].map(compute_text_hash)

    non_empty_clean = work["clean_text"].str.strip() != ""
    dropped_empty_clean = int((~non_empty_clean).sum())
    work = work.loc[non_empty_clean].copy()

    inconsistent_clean_count = 0
    if "label" in work.columns:
        grp = work.groupby("text_hash")["label"].nunique()
        conflict_hashes = grp[grp > 1].index
        inconsistent_clean_count = int(len(conflict_hashes))
        if drop_inconsistent_clean and inconsistent_clean_count > 0:
            work = work.loc[~work["text_hash"].isin(conflict_hashes)].copy()

    before_hash_dedup = len(work)
    work = work.drop_duplicates(subset=["text_hash"], keep="first").reset_index(drop=True)
    clean_duplicates_removed = int(before_hash_dedup - len(work))

    work["is_short"] = work["clean_text"].map(lambda t: is_short_email(t, min_words=min_words))
    short_count = int(work["is_short"].sum())
    if drop_short:
        work = work.loc[~work["is_short"]].reset_index(drop=True)

    summary = {
        "input_rows": int(len(df)),
        "dropped_empty_clean": dropped_empty_clean,
        "inconsistent_clean_hashes": inconsistent_clean_count,
        "clean_duplicates_removed": clean_duplicates_removed,
        "short_emails_flagged": short_count,
        "output_rows": int(len(work)),
    }
    return work, summary
