"""Data drift monitoring using Population Stability Index (PSI) and Kolmogorov-Smirnov test."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import ks_2samp


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current numeric distributions."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 2 or len(act) < 2:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(1, len(exp)), eps, None)
    act_pct = np.clip(act_counts / max(1, len(act)), eps, None)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def compute_ks_drift(
    reference_df: Any,
    current_df: Any,
    columns: list[str],
    p_threshold: float = 0.05,
) -> list[dict[str, Any]]:
    """Run KS 2-sample test and PSI across numeric monitoring columns."""
    report: list[dict[str, Any]] = []
    for col in columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = np.asarray(reference_df[col], dtype=float)
        cur_vals = np.asarray(current_df[col], dtype=float)
        if len(ref_vals) < 2 or len(cur_vals) < 2:
            continue
        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        psi_val = compute_psi(ref_vals, cur_vals)
        status = "drift_detected" if (psi_val >= 0.2 or p_val < p_threshold) else ("moderate_shift" if psi_val >= 0.1 else "stable")
        report.append(
            {
                "feature": col,
                "psi": round(psi_val, 4),
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 6),
                "ref_mean": round(float(np.mean(ref_vals)), 3),
                "cur_mean": round(float(np.mean(cur_vals)), 3),
                "status": status,
            }
        )
    return report
