"""Baseline TF-IDF + Logistic Regression phishing classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.classification.evaluator import (
    bootstrap_f1_ci,
    compute_metrics,
    measure_inference_latency,
    save_model_metadata,
)
from src.config import MODELS_DIR, RANDOM_SEED


class LogisticRegressionPhishingModel:
    """Interpretable baseline phishing classifier using Logistic Regression on TF-IDF."""

    model_name = "logreg"
    model_version = "1.0.0"

    def __init__(
        self,
        C: float = 2.0,
        penalty: str = "l2",
        max_iter: int = 1000,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.C = C
        self.penalty = penalty
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = LogisticRegression(
            C=C,
            penalty=penalty,
            class_weight="balanced",
            max_iter=max_iter,
            solver="liblinear" if penalty == "l1" else "lbfgs",
            random_state=random_state,
        )

    def tune_c(
        self,
        X_train: Any,
        y_train: np.ndarray,
        c_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
        cv_splits: int = 3,
    ) -> tuple[float, dict[float, float]]:
        """Select optimal regularization strength C via StratifiedKFold F1."""
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=self.random_state)
        scores: dict[float, float] = {}
        for c_val in c_grid:
            clf = LogisticRegression(
                C=c_val,
                penalty=self.penalty,
                class_weight="balanced",
                max_iter=self.max_iter,
                solver="liblinear" if self.penalty == "l1" else "lbfgs",
                random_state=self.random_state,
            )
            cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
            scores[c_val] = float(np.mean(cv_scores))
        best_c = max(scores, key=lambda k: scores[k])
        self.C = best_c
        self.model = LogisticRegression(
            C=best_c,
            penalty=self.penalty,
            class_weight="balanced",
            max_iter=self.max_iter,
            solver="liblinear" if self.penalty == "l1" else "lbfgs",
            random_state=self.random_state,
        )
        return best_c, scores

    def fit(self, X_train: Any, y_train: np.ndarray) -> "LogisticRegressionPhishingModel":
        self.model.fit(X_train, y_train)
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
        n_bench = min(500, X_test.shape[0])
        latency = measure_inference_latency(self.predict_proba, X_test[:n_bench], n_bench)
        metrics = compute_metrics(y_test, preds, probs, latency_ms_per_email=latency)
        ci_low, ci_high = bootstrap_f1_ci(np.asarray(y_test), preds, n_bootstrap=100)
        metrics["f1_ci_95"] = [round(ci_low, 4), round(ci_high, 4)]

        if save_metadata:
            save_model_metadata(
                model_name=self.model_name,
                model_version=self.model_version,
                params={"C": self.C, "penalty": self.penalty, "class_weight": "balanced"},
                metrics=metrics,
            )
        return {"model_name": self.model_name, "model_version": self.model_version, "metrics": metrics}

    def get_top_coefficients(self, feature_names: list[str], top_k: int = 20) -> dict[str, list[tuple[str, float]]]:
        """Return top positive (phishing) and negative (legitimate) TF-IDF weights."""
        coefs = self.model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-top_k:][::-1]
        top_neg_idx = np.argsort(coefs)[:top_k]
        return {
            "phishing_indicators": [(feature_names[i], float(coefs[i])) for i in top_pos_idx],
            "legitimate_indicators": [(feature_names[i], float(coefs[i])) for i in top_neg_idx],
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else MODELS_DIR / "logreg_model.joblib"
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "LogisticRegressionPhishingModel":
        target = Path(path) if path else MODELS_DIR / "logreg_model.joblib"
        return joblib.load(target)
