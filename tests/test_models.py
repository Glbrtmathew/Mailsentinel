"""Unit tests for classification models, evaluation metrics, and database persistence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.classification.evaluator import compare_models, compute_metrics
from src.data.db import EmailRecord, bulk_insert_emails, fetch_email_hash_to_id, get_engine, init_db
from src.preprocessing.text_cleaner import compute_text_hash


def test_models_predict_and_evaluate(trained_classic_bundle, sample_emails) -> None:
    tfidf, lr, xgb = trained_classic_bundle
    texts = [t for t, _ in sample_emails]
    y = np.array([lbl for _, lbl in sample_emails], dtype=int)

    X_tfidf = tfidf.transform(texts)
    lr_probs = lr.predict_proba(X_tfidf)
    assert lr_probs.shape == (len(sample_emails),)
    assert np.all((lr_probs >= 0.0) & (lr_probs <= 1.0))

    metrics = compute_metrics(y, (lr_probs >= 0.5).astype(int), lr_probs, latency_ms_per_email=1.2)
    assert metrics["f1"] >= 0.7
    comp_df = compare_models([{"model_name": "logreg", "metrics": metrics}])
    assert len(comp_df) == 1


def test_db_roundtrip_sqlite(tmp_path) -> None:
    db_path = tmp_path / "test_mailsentinel.db"
    engine = get_engine(f"sqlite:///{db_path}")
    init_db(engine)

    df = pd.DataFrame(
        {
            "raw_text": ["Email A text", "Email B text", "Email A text"],
            "clean_text": ["email a text", "email b text", "email a text"],
            "subject": ["S1", "S2", "S1"],
            "sender": ["a@x.com", "b@y.com", "a@x.com"],
            "sender_domain": ["x.com", "y.com", "x.com"],
            "reply_to": [None, None, None],
            "label": [0, 1, 0],
            "is_short": [False, False, False],
            "text_hash": [compute_text_hash("email a text"), compute_text_hash("email b text"), compute_text_hash("email a text")],
            "source": ["unit_test", "unit_test", "unit_test"],
        }
    )
    inserted = bulk_insert_emails(df, engine=engine)
    assert inserted == 2
    # Second insert should insert 0 duplicates
    inserted_again = bulk_insert_emails(df, engine=engine)
    assert inserted_again == 0

    mapping = fetch_email_hash_to_id(engine)
    assert len(mapping) == 2
