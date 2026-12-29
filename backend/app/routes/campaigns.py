"""Campaign listing and detail endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.app.database.session import get_db_engine, get_session_factory, is_db_available
from src.config import EVALUATION_DIR
from src.data.db import CampaignEmailRecord, CampaignRecord, EmailRecord, UrlRecord

router = APIRouter(tags=["campaigns"])


@router.get("/campaigns")
def list_campaigns() -> dict[str, Any]:
    if is_db_available():
        factory = get_session_factory(get_db_engine())
        with factory() as session:
            rows = session.query(CampaignRecord).order_by(CampaignRecord.size.desc()).all()
            if rows:
                return {
                    "source": "postgresql",
                    "count": len(rows),
                    "campaigns": [
                        {
                            "campaign_id": c.campaign_id,
                            "campaign_name": c.campaign_name,
                            "cluster_method": c.cluster_method,
                            "size": c.size,
                            "top_terms": c.top_terms or [],
                            "top_domains": c.top_domains or [],
                            "first_seen": c.first_seen.isoformat() if c.first_seen else None,
                            "last_seen": c.last_seen.isoformat() if c.last_seen else None,
                        }
                        for c in rows
                    ],
                }

    fallback_file = EVALUATION_DIR / "campaigns_summary.json"
    if fallback_file.exists():
        data = json.loads(fallback_file.read_text(encoding="utf-8"))
        return {"source": "artifact", "count": len(data), "campaigns": data}

    return {"source": "empty", "count": 0, "campaigns": []}


@router.get("/campaigns/{campaign_id}")
def get_campaign_detail(campaign_id: int) -> dict[str, Any]:
    if is_db_available():
        factory = get_session_factory(get_db_engine())
        with factory() as session:
            campaign = session.query(CampaignRecord).filter(CampaignRecord.campaign_id == campaign_id).first()
            if campaign is not None:
                links = (
                    session.query(CampaignEmailRecord, EmailRecord)
                    .join(EmailRecord, CampaignEmailRecord.email_id == EmailRecord.email_id)
                    .filter(CampaignEmailRecord.campaign_id == campaign_id)
                    .order_by(CampaignEmailRecord.similarity.desc())
                    .limit(100)
                    .all()
                )
                email_ids = [e.email_id for _, e in links]
                urls = (
                    session.query(UrlRecord).filter(UrlRecord.email_id.in_(email_ids)).limit(200).all()
                    if email_ids
                    else []
                )
                return {
                    "campaign_id": campaign.campaign_id,
                    "campaign_name": campaign.campaign_name,
                    "cluster_method": campaign.cluster_method,
                    "size": campaign.size,
                    "top_terms": campaign.top_terms or [],
                    "top_domains": campaign.top_domains or [],
                    "emails": [
                        {
                            "email_id": e.email_id,
                            "subject": e.subject,
                            "sender": e.sender,
                            "sender_domain": e.sender_domain,
                            "similarity": link.similarity,
                            "preview": (e.raw_text or "")[:200],
                        }
                        for link, e in links
                    ],
                    "urls": [
                        {
                            "url": u.url,
                            "domain": u.domain,
                            "is_ip_based": u.is_ip_based,
                            "is_shortened": u.is_shortened,
                        }
                        for u in urls
                    ],
                }

    fallback_file = EVALUATION_DIR / "campaigns_summary.json"
    if fallback_file.exists():
        data = json.loads(fallback_file.read_text(encoding="utf-8"))
        for c in data:
            if int(c.get("campaign_id", c.get("cluster_id", -1) + 1)) == campaign_id:
                return {**c, "emails": [], "urls": []}

    raise HTTPException(status_code=404, detail=f"Campaign {campaign_id} not found.")
