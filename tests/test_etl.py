"""End-to-end tests for real-time ETL persistence and historical dataset separation."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.app.schemas.api_schemas import PredictRequest
from backend.app.services.prediction_service import PredictionService
from src.data.db import (
    EmailFeatureRecord,
    EmailRecord,
    PredictionRecord,
    UrlRecord,
    get_engine,
    init_db,
)


def test_realtime_etl_persistence_matches_dataset_format(tmp_path, trained_classic_bundle) -> None:
    tfidf, lr, xgb = trained_classic_bundle
    db_path = tmp_path / "realtime_etl.db"
    engine = get_engine(f"sqlite:///{db_path}")
    init_db(engine)

    svc = PredictionService()
    svc.tfidf = tfidf
    svc.logreg = lr
    svc.xgboost = xgb

    req = PredictRequest(
        text="URGENT: Wire transfer $48,500 to account 8842109482 at http://192.168.1.55/login attached invoice.pdf.exe",
        subject="URGENT Wire Transfer",
        sender="ceo@fake.xyz",
        reply_to="attacker@gmail.com",
        model_name="xgboost",
        persist=True,
        source="realtime_check",
    )

    with Session(engine) as session:
        resp = svc.predict_one(req, db=session)
        assert resp.persisted is True
        assert resp.email_id is not None
        assert resp.source == "realtime_check"

        email_row = session.query(EmailRecord).filter(EmailRecord.email_id == resp.email_id).first()
        assert email_row is not None
        assert email_row.label == resp.predicted_label
        assert email_row.label in (0, 1)
        assert email_row.source == "realtime_check"

        feat_row = session.query(EmailFeatureRecord).filter(EmailFeatureRecord.email_id == resp.email_id).first()
        assert feat_row is not None
        assert feat_row.features_json["is_realtime"] is True

        url_rows = session.query(UrlRecord).filter(UrlRecord.email_id == resp.email_id).all()
        assert len(url_rows) == 1
        assert url_rows[0].is_ip_based is True

        pred_row = session.query(PredictionRecord).filter(PredictionRecord.email_id == resp.email_id).first()
        assert pred_row is not None
        assert pred_row.action == resp.action

        # Re-submitting identical text must not create duplicate emails rows
        resp2 = svc.predict_one(req, db=session)
        assert resp2.email_id == resp.email_id
        assert session.query(EmailRecord).count() == 1
        assert session.query(PredictionRecord).count() == 2
