"""XGBoost phishing classifier combining TF-IDF sparse features and structured email signals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack, issparse
from xgboost import XGBClassifier

from src.classification.evaluator import (
    bootstrap_f1_ci,
    compute_metrics,
    measure_inference_latency,
    save_model_metadata,
)
from src.config import MODELS_DIR, RANDOM_SEED


def combine_tfidf_and_structured(
    X_tfidf: csr_matrix,
    X_structured: np.ndarray | None,
) -> csr_matrix:
    """Horizontally stack sparse TF-IDF matrix with structured numeric features."""
    if X_structured is None or X_structured.size == 0:
        return X_tfidf
    struct_sparse = csr_matrix(X_structured.astype(np.float32))
    return hstack([X_tfidf, struct_sparse], format="csr")


class XGBoostPhishingModel:
    """Tree-boosted classifier over combined TF-IDF n-grams and header/URL/attachment features."""

    model_name = "xgboost"
    model_version = "1.0.0"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.85,
        colsample_bytree: float = 0.8,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
    ) -> None:
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "eval_metric": "logloss",
            "tree_method": "hist",
        }
        self.model = XGBClassifier(**self.params)
        self.feature_names: list[str] = []

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        X_val: Any | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> "XGBoostPhishingModel":
        y_arr = np.asarray(y_train, dtype=int)
        pos = max(1, int((y_arr == 1).sum()))
        neg = max(1, int((y_arr == 0).sum()))
        self.model.set_params(scale_pos_weight=round(neg / pos, 4))

        if feature_names is not None:
            self.feature_names = list(feature_names)

        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, np.asarray(y_val, dtype=int))]
            fit_kwargs["verbose"] = False

        self.model.fit(X_train, y_arr, **fit_kwargs)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(
        self,
        X_test: Any,
        y_test: np.ndarray,
        threshold: float = 0.5,
        save_metadata: bool = True,
    ) -> dict[str, Any]:
        probs = self.predict_proba(X_test)
        preds = (probs >= threshold).astype(int)
        n_bench = min(500, X_test.shape[0] if issparse(X_test) else len(X_test))
        latency = measure_inference_latency(self.predict_proba, X_test[:n_bench], n_bench)
        metrics = compute_metrics(y_test, preds, probs, latency_ms_per_email=latency)
        ci_low, ci_high = bootstrap_f1_ci(np.asarray(y_test), preds, n_bootstrap=100)
        metrics["f1_ci_95"] = [round(ci_low, 4), round(ci_high, 4)]

        if save_metadata:
            save_model_metadata(
                model_name=self.model_name,
                model_version=self.model_version,
                params=self.params,
                metrics=metrics,
            )
        return {"model_name": self.model_name, "model_version": self.model_version, "metrics": metrics}

    def get_feature_importance(self, top_k: int = 25) -> list[tuple[str, float]]:
        importances = self.model.feature_importances_
        idx = np.argsort(importances)[-top_k:][::-1]
        names = self.feature_names if len(self.feature_names) == len(importances) else [f"f_{i}" for i in range(len(importances))]
        return [(names[i], float(importances[i])) for i in idx]

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else MODELS_DIR / "xgboost_model.joblib"
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "XGBoostPhishingModel":
        target = Path(path) if path else MODELS_DIR / "xgboost_model.joblib"
        return joblib.load(target)
