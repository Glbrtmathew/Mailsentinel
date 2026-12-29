"""CSV dataset loading, schema normalization, and data quality auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_PATH, PROJECT_ROOT

TEXT_COLUMN_CANDIDATES = ("text", "email_text", "body", "content", "message")
LABEL_PHISHING_TOKENS = {"1", "1.0", "phishing", "spam", "malicious", "fraud", "true"}
LABEL_LEGIT_TOKENS = {"0", "0.0", "legitimate", "legit", "safe", "ham", "benign", "false"}


@dataclass
class DataAuditReport:
    """Summary statistics from auditing a raw email CSV dataset."""

    total_rows: int
    columns: list[str]
    missing_text_rows: int
    missing_label_rows: int
    invalid_label_rows: int
    empty_text_rows: int
    exact_duplicate_rows: int
    inconsistent_label_texts: int
    valid_rows_after_dedup: int
    label_distribution: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_label(value: Any) -> int | None:
    """Convert raw label representations to binary int (0=legitimate, 1=phishing)."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if value in (0, 0.0):
            return 0
        if value in (1, 1.0):
            return 1
        return None
    token = str(value).strip().lower()
    if token in LABEL_PHISHING_TOKENS:
        return 1
    if token in LABEL_LEGIT_TOKENS:
        return 0
    return None


def resolve_dataset_path(csv_path: str | Path | None = None) -> Path:
    """Resolve dataset CSV path with fallback from data/dataset.csv to Dataset.csv."""
    if csv_path is not None:
        path = Path(csv_path)
        return path if path.is_absolute() else PROJECT_ROOT / path
    if DATA_PATH.exists():
        return DATA_PATH
    fallback = PROJECT_ROOT / "Dataset.csv"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH} or {fallback}")


def _detect_text_column(columns: list[str]) -> str:
    lowered = {col.lower().strip(): col for col in columns}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]
    raise ValueError(
        f"No text column found in {columns}. Expected one of {TEXT_COLUMN_CANDIDATES}."
    )


def load_and_audit_dataset(
    csv_path: str | Path | None = None,
    nrows: int | None = None,
    drop_inconsistent_labels: bool = True,
) -> tuple[pd.DataFrame, DataAuditReport]:
    """Load CSV, normalize schema, audit quality issues, and deduplicate exact texts."""
    resolved_path = resolve_dataset_path(csv_path)
    df = pd.read_csv(resolved_path, nrows=nrows, low_memory=False)
    total_rows = len(df)
    orig_columns = df.columns.tolist()

    text_col = _detect_text_column(orig_columns)
    lowered = {col.lower().strip(): col for col in orig_columns}
    if "label" not in lowered:
        raise ValueError(f"Required 'label' column not found in {orig_columns}")
    label_col = lowered["label"]

    work = pd.DataFrame()
    work["raw_text"] = df[text_col]
    work["raw_label"] = df[label_col]

    for opt_col in ("subject", "sender", "reply_to", "urls", "attachments", "source"):
        if opt_col in lowered:
            work[opt_col] = df[lowered[opt_col]]

    missing_text_rows = int(work["raw_text"].isna().sum())
    missing_label_rows = int(work["raw_label"].isna().sum())

    work["label"] = work["raw_label"].map(normalize_label)
    invalid_label_rows = int(work["raw_label"].notna().sum() - work["label"].notna().sum())

    work = work.dropna(subset=["raw_text", "label"]).copy()
    work["raw_text"] = work["raw_text"].astype(str)
    work["label"] = work["label"].astype(int)

    empty_mask = work["raw_text"].str.strip() == ""
    empty_text_rows = int(empty_mask.sum())
    work = work.loc[~empty_mask].copy()

    # Check inconsistent labels for identical raw_text before deduplication
    label_nunique = work.groupby("raw_text")["label"].nunique()
    inconsistent_texts = label_nunique[label_nunique > 1].index
    inconsistent_label_texts = int(len(inconsistent_texts))
    if drop_inconsistent_labels and inconsistent_label_texts > 0:
        work = work.loc[~work["raw_text"].isin(inconsistent_texts)].copy()

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["raw_text"], keep="first").reset_index(drop=True)
    exact_duplicate_rows = int(before_dedup - len(work))

    work = work.drop(columns=["raw_label"])
    if "source" not in work.columns:
        work["source"] = resolved_path.name

    dist = {int(k): int(v) for k, v in work["label"].value_counts().to_dict().items()}
    report = DataAuditReport(
        total_rows=total_rows,
        columns=orig_columns,
        missing_text_rows=missing_text_rows,
        missing_label_rows=missing_label_rows,
        invalid_label_rows=invalid_label_rows,
        empty_text_rows=empty_text_rows,
        exact_duplicate_rows=exact_duplicate_rows,
        inconsistent_label_texts=inconsistent_label_texts,
        valid_rows_after_dedup=len(work),
        label_distribution=dist,
    )
    return work, report
