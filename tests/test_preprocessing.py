"""Unit tests for data loading and text preprocessing."""

from __future__ import annotations

import pandas as pd

from src.data.loader import load_and_audit_dataset, normalize_label
from src.preprocessing.text_cleaner import (
    clean_text,
    compute_text_hash,
    is_short_email,
    normalize_spaced_tokens,
    preprocess_dataframe,
)


def test_normalize_label_variants() -> None:
    assert normalize_label(1) == 1
    assert normalize_label(1.0) == 1
    assert normalize_label("Phishing") == 1
    assert normalize_label("spam") == 1
    assert normalize_label(0) == 0
    assert normalize_label("legitimate") == 0
    assert normalize_label("Safe") == 0
    assert normalize_label(None) is None


def test_normalize_spaced_tokens_and_clean_text() -> None:
    raw = "<html><body>Hello! Visit http : / / www . evil - login . xyz / auth or mail admin @ company . com for $ 500 .</body></html>"
    joined = normalize_spaced_tokens(raw)
    assert "http://www.evil-login.xyz/auth" in joined.lower()
    assert "admin@company.com" in joined.lower()

    cleaned = clean_text(raw)
    assert "<url>" in cleaned
    assert "<email>" in cleaned
    assert "<num>" in cleaned
    assert "<html>" not in cleaned


def test_preprocess_dedup_and_conflict_resolution() -> None:
    df = pd.DataFrame(
        {
            "raw_text": [
                "Click http://phish.xyz now to verify account",
                "  click   http://phish.xyz   now to verify account ",  # clean duplicate
                "Ambiguous text message here today",
                "Ambiguous text message here today",  # same text, conflicting label
                "Hi",  # short email
            ],
            "label": [1, 1, 0, 1, 0],
        }
    )
    out, summary = preprocess_dataframe(df, min_words=4, drop_short=False)
    assert summary["clean_duplicates_removed"] == 1
    assert summary["inconsistent_clean_hashes"] == 1
    assert summary["short_emails_flagged"] == 1
    assert len(out) == 2
    assert out["text_hash"].nunique() == 2


def test_load_and_audit_dataset_from_csv(tmp_path) -> None:
    csv_file = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            "body": ["Email one body text", "Email one body text", None, "Email two legitimate"],
            "label": ["phishing", "phishing", "safe", "safe"],
        }
    ).to_csv(csv_file, index=False)

    df, report = load_and_audit_dataset(csv_file)
    assert report.total_rows == 4
    assert report.missing_text_rows == 1
    assert report.exact_duplicate_rows == 1
    assert report.valid_rows_after_dedup == 2
    assert len(df) == 2
    assert set(df["label"]) == {0, 1}


def test_is_short_email_and_hash() -> None:
    assert is_short_email("ok thanks <url>", min_words=3) is True
    assert is_short_email("please review the attached financial report", min_words=3) is False
    assert compute_text_hash("Hello  World") == compute_text_hash("hello world")
