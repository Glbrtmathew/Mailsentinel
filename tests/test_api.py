"""Unit tests for FastAPI backend endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.prediction_service import PredictionService, get_prediction_service


def test_api_health_predict_and_batch(trained_classic_bundle, monkeypatch) -> None:
    tfidf, lr, xgb = trained_classic_bundle

    svc = PredictionService()
    svc.tfidf = tfidf
    svc.logreg = lr
    svc.xgboost = xgb

    monkeypatch.setattr("backend.app.routes.health.get_prediction_service", lambda: svc)
    monkeypatch.setattr("backend.app.routes.predict.get_prediction_service", lambda: svc)

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "xgboost" in health.json()["loaded_models"]

    pred = client.post(
        "/predict",
        json={
            "text": "URGENT wire transfer! Verify your bank account at http://192.168.1.55/login attached invoice.pdf.exe",
            "sender": "ceo@fake.xyz",
            "reply_to": "attacker@gmail.com",
            "model_name": "xgboost",
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert body["action"] in {"allow", "flag", "quarantine"}
    assert 0.0 <= body["risk_score"] <= 100.0
    assert 0.0 <= body["probability"] <= 1.0
    assert "risk_breakdown" in body

    batch = client.post(
        "/predict/batch",
        json={
            "emails": [
                {"text": "Weekly architecture sync reminder", "model_name": "logreg"},
                {"text": "URGENT verify bank account immediately", "model_name": "xgboost"},
            ]
        },
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2


def test_api_validation_rejects_blank_text() -> None:
    client = TestClient(app)
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 422


def test_api_read_endpoints_respond() -> None:
    client = TestClient(app)
    assert client.get("/campaigns").status_code == 200
    assert client.get("/graph").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.get("/emails").status_code == 200
