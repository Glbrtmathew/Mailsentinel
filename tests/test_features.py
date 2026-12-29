"""Unit tests for header, URL, attachment, and text feature extraction."""

from __future__ import annotations

from src.feature_engineering.attachment_features import extract_attachment_features
from src.feature_engineering.header_features import extract_header_features
from src.feature_engineering.pipeline import NUMERIC_FEATURE_COLUMNS, FeatureExtractor
from src.feature_engineering.url_features import extract_url_features


def test_header_mismatch_and_bec_detection() -> None:
    raw = """From: ceo@acme-corp.com
Reply-To: wire-dept@gmail.com
Subject: URGENT: Executive Wire Transfer
SPF=fail please process immediately."""
    feats = extract_header_features(raw)
    assert feats["sender"] == "ceo@acme-corp.com"
    assert feats["sender_domain"] == "acme-corp.com"
    assert feats["reply_to_domain"] == "gmail.com"
    assert feats["sender_reply_mismatch"] is True
    assert feats["has_auth_fail"] is True
    assert feats["has_exec_impersonation"] is True


def test_url_intelligence_extraction() -> None:
    raw = "Verify at http://192.168.10.2/login and http://bit.ly/3xYz and http://a.b.c.d.login.xyz/auth?u=1@2"
    agg, urls = extract_url_features(raw)
    assert agg["num_urls"] == 3
    assert agg["has_ip_url"] is True
    assert agg["has_shortened_url"] is True
    assert agg["has_suspicious_tld"] is True
    assert agg["has_at_in_url"] is True
    assert agg["max_subdomains"] >= 3
    assert len(urls) == 3


def test_attachment_risk_and_double_extension() -> None:
    raw = "See attached file: invoice_2026.pdf.exe for immediate review."
    feats = extract_attachment_features(raw)
    assert feats["num_attachments"] >= 1
    assert feats["risky_attachment"] is True
    assert feats["has_double_extension"] is True


def test_feature_extractor_canonical_matrix() -> None:
    extractor = FeatureExtractor()
    feats, urls = extractor.extract_single(
        "Urgent payment required at http://bit.ly/paynow! See attached file: form.xlsm",
        sender="billing@vendor.com",
        reply_to="hacker@evil.tk",
    )
    for col in NUMERIC_FEATURE_COLUMNS:
        assert col in feats
    assert feats["sender_reply_mismatch"] is True
    assert feats["has_urgent_words"] is True
    assert feats["has_shortened_url"] is True
    assert feats["risky_attachment"] is True
    assert len(urls) == 1
