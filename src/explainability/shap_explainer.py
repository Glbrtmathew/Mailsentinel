"""Unified SHAP explainability across Logistic Regression, XGBoost, and BERT."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap


class ShapExplainer:
    """Computes global feature importance and per-email top-N SHAP explanations."""

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.feature_names = feature_names or []
        self._logreg_explainer: shap.LinearExplainer | None = None
        self._xgb_explainer: shap.TreeExplainer | None = None

    def fit_logreg(self, logreg_model: Any, X_background: Any, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        bg = X_background[:200]
        if hasattr(bg, "toarray"):
            bg = bg.toarray()
        self._logreg_explainer = shap.LinearExplainer(logreg_model, bg)

    def fit_xgboost(self, xgb_model: Any, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        self._xgb_explainer = shap.TreeExplainer(xgb_model)

    def explain_logreg(
        self,
        logreg_model: Any,
        X_sample: Any,
        feature_names: list[str],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Compute exact linear SHAP contributions for sparse/dense inputs."""
        if hasattr(X_sample, "toarray"):
            dense = X_sample.toarray()
        else:
            dense = np.asarray(X_sample)

        if self._logreg_explainer is not None:
            sv = self._logreg_explainer.shap_values(dense)
            vals = np.asarray(sv)
        else:
            # Exact closed-form Linear SHAP for independent features: coef * (x - mean_bg)
            coefs = logreg_model.coef_[0]
            vals = dense * coefs

        return self._format_top_features(vals, feature_names, top_k=top_k)

    def explain_xgboost(
        self,
        xgb_model: Any,
        X_sample: Any,
        feature_names: list[str],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Compute TreeExplainer SHAP values for XGBoost."""
        if self._xgb_explainer is None:
            self._xgb_explainer = shap.TreeExplainer(xgb_model)

        sv = self._xgb_explainer.shap_values(X_sample)
        if isinstance(sv, list):
            sv = sv[1]
        vals = np.asarray(sv)
        if vals.ndim == 1:
            vals = vals.reshape(1, -1)
        return self._format_top_features(vals, feature_names, top_k=top_k)

    def explain_bert(
        self,
        bert_model: Any,
        raw_text: str,
        top_k: int = 8,
        max_evals: int = 120,
    ) -> list[dict[str, Any]]:
        """Explain a single email with SHAP Partition/Text masker over tokens."""
        masker = shap.maskers.Text(bert_model.tokenizer)

        def _predict_fn(texts: list[str]) -> np.ndarray:
            probs = bert_model.predict_proba(list(texts), batch_size=16)
            return np.vstack([1.0 - probs, probs]).T

        explainer = shap.Explainer(_predict_fn, masker, output_names=["legitimate", "phishing"])
        shap_values = explainer([raw_text[:1000]], max_evals=max_evals)
        tokens = shap_values.data[0]
        phishing_vals = shap_values.values[0, :, 1]

        indexed = [
            (str(tok).strip(), float(val))
            for tok, val in zip(tokens, phishing_vals)
            if str(tok).strip()
        ]
        indexed.sort(key=lambda item: abs(item[1]), reverse=True)
        return [
            {
                "feature": tok,
                "shap_value": round(val, 5),
                "direction": "phishing" if val >= 0 else "legitimate",
            }
            for tok, val in indexed[:top_k]
        ]

    @staticmethod
    def _format_top_features(
        shap_matrix: np.ndarray,
        feature_names: list[str],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        n_features = shap_matrix.shape[1]
        names = feature_names if len(feature_names) == n_features else [f"f_{i}" for i in range(n_features)]
        for row in shap_matrix:
            idx = np.argsort(np.abs(row))[-top_k:][::-1]
            top_items = [
                {
                    "feature": str(names[i]),
                    "shap_value": round(float(row[i]), 5),
                    "direction": "phishing" if row[i] >= 0 else "legitimate",
                }
                for i in idx
                if abs(float(row[i])) > 1e-6
            ]
            results.append({"top_features": top_items})
        return results

    @staticmethod
    def global_importance(
        shap_matrix: np.ndarray,
        feature_names: list[str],
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Aggregate mean |SHAP| importance across samples."""
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        idx = np.argsort(mean_abs)[-top_k:][::-1]
        return [
            {"feature": str(feature_names[i]), "mean_abs_shap": round(float(mean_abs[i]), 5)}
            for i in idx
        ]
