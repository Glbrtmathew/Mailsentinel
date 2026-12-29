"""Model evaluation, latency, and drift monitoring metrics endpoint."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from src.config import EVALUATION_DIR, METADATA_DIR

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    models_meta: list[dict[str, Any]] = []
    if METADATA_DIR.exists():
        for path in sorted(METADATA_DIR.glob("*_metadata.json")):
            models_meta.append(json.loads(path.read_text(encoding="utf-8")))

    comparison: list[dict[str, Any]] = []
    comp_json = EVALUATION_DIR / "model_comparison.json"
    if comp_json.exists():
        comparison = json.loads(comp_json.read_text(encoding="utf-8"))

    drift_report: list[dict[str, Any]] = []
    drift_json = EVALUATION_DIR / "drift_report.json"
    if drift_json.exists():
        drift_report = json.loads(drift_json.read_text(encoding="utf-8"))

    return {
        "models": models_meta,
        "comparison": comparison,
        "drift_report": drift_report,
    }
