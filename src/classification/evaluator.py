"""Evaluation metrics, bootstrap confidence intervals, and model comparison utilities."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import EVALUATION_DIR, METADATA_DIR, RANDOM_SEED


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    latency_ms_per_email: float | None = None,
) -> dict[str, Any]:
    """Compute binary classification metrics for phishing detection."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        "support_legit": int((y_true == 0).sum()),
        "support_phishing": int((y_true == 1).sum()),
    }
    if latency_ms_per_email is not None:
        metrics["latency_ms_per_email"] = float(latency_ms_per_email)
    return metrics


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for F1 score."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return (0.0, 0.0)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores.append(float(f1_score(y_true[idx], y_pred[idx], zero_division=0)))
    return (float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5)))


def measure_inference_latency(
    predict_fn: Callable[[Any], Any],
    sample_inputs: Any,
    n_items: int,
) -> float:
    """Measure average inference latency in milliseconds per email."""
    start = time.perf_counter()
    predict_fn(sample_inputs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / max(1, n_items)


def save_model_metadata(
    model_name: str,
    model_version: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
    metadata_dir: Path | None = None,
) -> Path:
    """Persist model metadata JSON to models/metadata/."""
    target_dir = metadata_dir or METADATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "model_version": model_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "metrics": metrics,
        **(extra or {}),
    }
    out_path = target_dir / f"{model_name}_metadata.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def compare_models(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build comparison table from multiple model evaluation dicts."""
    rows: list[dict[str, Any]] = []
    for item in results:
        m = item["metrics"]
        rows.append(
            {
                "model_name": item["model_name"],
                "model_version": item.get("model_version", "1.0.0"),
                "accuracy": round(m["accuracy"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "roc_auc": round(m["roc_auc"], 4),
                "pr_auc": round(m["pr_auc"], 4),
                "latency_ms_per_email": round(m.get("latency_ms_per_email", 0.0), 3),
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
            }
        )
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def save_evaluation_report(
    comparison_df: pd.DataFrame,
    detailed_results: list[dict[str, Any]],
    evaluation_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Save CSV and JSON model comparison reports to reports/evaluation/."""
    target_dir = evaluation_dir or EVALUATION_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "model_comparison.csv"
    json_path = target_dir / "model_comparison.json"
    comparison_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(detailed_results, indent=2), encoding="utf-8")
    return csv_path, json_path
