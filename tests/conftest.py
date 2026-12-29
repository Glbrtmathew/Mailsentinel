"""Shared pytest fixtures for MailSentinel unit and API tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.classification.logistic_regression import LogisticRegressionPhishingModel
from src.classification.tfidf import TfidfFeaturePipeline
from src.classification.xgboost_model import XGBoostPhishingModel, combine_tfidf_and_structured
from src.feature_engineering.pipeline import NUMERIC_FEATURE_COLUMNS, FeatureExtractor
from src.preprocessing.text_cleaner import clean_text


@pytest.fixture
def sample_emails() -> list[tuple[str, int]]:
    return [
        (
            "URGENT: Verify your bank account immediately at http://192.168.1.55/login to avoid wire transfer freeze! Attached invoice.pdf.exe",
            1,
        ),
        (
            "Action required: Your password expired. Click http://bit.ly/reset-acct now to confirm your account credentials.",
            1,
        ),
        (
            "CEO Request: Please process urgent wire transfer of $25,000 to new beneficiary account 99123456 today.",
            1,
        ),
        (
            "Security alert: Unauthorized login attempt detected. Verify your account at http://verify-login.xyz/auth",
            1,
        ),
        (
            "Hi team, please find attached the Q3 financial summary spreadsheet q3_report.xlsx for tomorrow's meeting.",
            0,
        ),
        (
            "Following up on our engineering standup: the pull request for the caching layer has been merged to main.",
            0,
        ),
        (
            "Good morning, here are the updated volume nominations for April 1st as discussed on our call.",
            0,
        ),
        (
            "Reminder: Weekly architecture sync starts at 10:00 AM in Conference Room B. Agenda attached.",
            0,
        ),
    ]


@pytest.fixture
def trained_classic_bundle(tmp_path, sample_emails):
    texts = [clean_text(t) for t, _ in sample_emails]
    labels = np.array([y for _, y in sample_emails], dtype=int)

    tfidf = TfidfFeaturePipeline(ngram_range=(1, 2), max_features=200, min_df=1, max_df=1.0)
    X_tfidf = tfidf.fit_transform(texts)

    lr = LogisticRegressionPhishingModel(C=1.0)
    lr.fit(X_tfidf, labels)

    extractor = FeatureExtractor()
    struct_rows = []
    for raw, cln in zip([t for t, _ in sample_emails], texts):
        feats, _ = extractor.extract_single(raw, clean_text=cln)
        struct_rows.append([float(feats[c]) for c in NUMERIC_FEATURE_COLUMNS])
    X_struct = np.array(struct_rows, dtype=np.float32)
    X_comb = combine_tfidf_and_structured(X_tfidf, X_struct)

    xgb = XGBoostPhishingModel(n_estimators=10, max_depth=3, learning_rate=0.2)
    xgb.fit(X_comb, labels, feature_names=tfidf.get_feature_names() + NUMERIC_FEATURE_COLUMNS)

    return tfidf, lr, xgb
