"""Unified structured feature extraction pipeline for training and inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.feature_engineering.attachment_features import extract_attachment_features
from src.feature_engineering.header_features import extract_header_features
from src.feature_engineering.text_features import extract_text_features
from src.feature_engineering.url_features import extract_url_features

NUMERIC_FEATURE_COLUMNS = [
    "text_length",
    "word_count",
    "num_urls",
    "unique_url_domains",
    "max_url_length",
    "max_subdomains",
    "has_ip_url",
    "has_shortened_url",
    "has_at_in_url",
    "has_suspicious_tld",
    "max_domain_hyphens",
    "num_exclamation",
    "num_question",
    "uppercase_ratio",
    "digit_ratio",
    "has_urgent_words",
    "urgent_word_count",
    "has_bec_keywords",
    "bec_keyword_count",
    "has_html_tags",
    "sender_reply_mismatch",
    "has_auth_fail",
    "has_auth_pass",
    "has_exec_impersonation",
    "has_subject_re_fwd",
    "num_attachments",
    "risky_attachment",
    "has_double_extension",
]


class FeatureExtractor:
    """Extracts structured header, URL, attachment, and text features for emails."""

    feature_columns: list[str] = NUMERIC_FEATURE_COLUMNS

    def extract_single(
        self,
        raw_text: str,
        clean_text: str | None = None,
        subject: str | None = None,
        sender: str | None = None,
        reply_to: str | None = None,
        urls: str | list[str] | None = None,
        attachments: str | list[str] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Extract complete structured feature dict and per-URL records for one email."""
        header = extract_header_features(raw_text, subject=subject, sender=sender, reply_to=reply_to)
        url_agg, url_records = extract_url_features(raw_text, explicit_urls=urls)
        attach = extract_attachment_features(raw_text, explicit_attachments=attachments)
        text_feats = extract_text_features(raw_text, clean_text=clean_text)

        combined: dict[str, Any] = {}
        combined.update(text_feats)
        combined.update(url_agg)
        combined.update(header)
        combined.update(attach)
        return combined, url_records

    def transform_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Extract feature matrix DataFrame and per-email URL records for a preprocessed DataFrame."""
        rows: list[dict[str, Any]] = []
        all_urls: list[dict[str, Any]] = []

        has_clean = "clean_text" in df.columns
        for idx, row in df.iterrows():
            combined, url_records = self.extract_single(
                raw_text=row["raw_text"],
                clean_text=row["clean_text"] if has_clean else None,
                subject=row.get("subject") if "subject" in df.columns else None,
                sender=row.get("sender") if "sender" in df.columns else None,
                reply_to=row.get("reply_to") if "reply_to" in df.columns else None,
                urls=row.get("urls") if "urls" in df.columns else None,
                attachments=row.get("attachments") if "attachments" in df.columns else None,
            )
            combined["_row_idx"] = idx
            rows.append(combined)
            for u in url_records:
                u_copy = dict(u)
                u_copy["_row_idx"] = idx
                all_urls.append(u_copy)

        feat_df = pd.DataFrame(rows)
        return feat_df, all_urls

    @staticmethod
    def to_numeric_matrix(feat_df: pd.DataFrame) -> np.ndarray:
        """Convert extracted feature DataFrame into float32 matrix in canonical column order."""
        mat = feat_df[NUMERIC_FEATURE_COLUMNS].copy()
        for col in mat.columns:
            mat[col] = mat[col].astype(float)
        return mat.to_numpy(dtype=np.float32)


def extract_all_features_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Convenience function to run FeatureExtractor on a DataFrame."""
    return FeatureExtractor().transform_dataframe(df)
