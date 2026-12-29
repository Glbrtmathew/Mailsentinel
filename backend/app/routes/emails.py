"""Email listing endpoint with label and action filters."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query
from sqlalchemy import desc

from backend.app.database.session import get_db_engine, get_session_factory, is_db_available
from src.data.db import EmailRecord, PredictionRecord

router = APIRouter(tags=["emails"])


@router.get("/emails")
def list_emails(
    label: int | None = Query(default=None, ge=0, le=1),
    action: str | None = Query(default=None, pattern="^(allow|flag|quarantine)$"),
    source: str | None = Query(default=None, description="Filter sumber: realtime_check | dataset.csv"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    if not is_db_available():
        return {"source": "unavailable", "total": 0, "items": []}

    factory = get_session_factory(get_db_engine())
    with factory() as session:
        query = session.query(EmailRecord, PredictionRecord).outerjoin(
            PredictionRecord, EmailRecord.email_id == PredictionRecord.email_id
        )
        if label is not None:
            query = query.filter(EmailRecord.label == label)
        if action is not None:
            query = query.filter(PredictionRecord.action == action)
        if source is not None:
            query = query.filter(EmailRecord.source == source)

        total = query.count()
        rows = (
            query.order_by(desc(EmailRecord.email_id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        items = [
            {
                "email_id": email.email_id,
                "subject": email.subject,
                "sender": email.sender,
                "sender_domain": email.sender_domain,
                "label": email.label,
                "is_short": email.is_short,
                "source": email.source,
                "is_realtime": email.source != "dataset.csv",
                "text_preview": (email.raw_text or "")[:240],
                "predicted_label": pred.predicted_label if pred else None,
                "probability": pred.probability if pred else None,
                "risk_score": pred.risk_score if pred else None,
                "action": pred.action if pred else None,
                "model_name": pred.model_name if pred else None,
                "created_at": email.created_at.isoformat() if email.created_at else None,
            }
            for email, pred in rows
        ]
    return {"source": "postgresql", "total": total, "items": items}
