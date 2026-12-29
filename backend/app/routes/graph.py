"""Threat graph endpoint returning nodes, edges, and centrality metrics."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Query

from backend.app.database.session import get_db_engine, get_session_factory, is_db_available
from src.config import EVALUATION_DIR
from src.data.db import CampaignEmailRecord, CampaignRecord, EmailRecord, UrlRecord
from src.graph.threat_graph import ThreatGraphAnalyzer

router = APIRouter(tags=["graph"])


@router.get("/graph")
def get_threat_graph(max_nodes: int = Query(default=150, ge=10, le=500)) -> dict[str, Any]:
    if is_db_available():
        factory = get_session_factory(get_db_engine())
        with factory() as session:
            phish_emails = (
                session.query(EmailRecord)
                .filter(EmailRecord.label == 1)
                .limit(300)
                .all()
            )
            if phish_emails:
                eids = [e.email_id for e in phish_emails]
                urls = session.query(UrlRecord).filter(UrlRecord.email_id.in_(eids)).limit(600).all()
                links = (
                    session.query(CampaignEmailRecord, CampaignRecord)
                    .join(CampaignRecord, CampaignEmailRecord.campaign_id == CampaignRecord.campaign_id)
                    .filter(CampaignEmailRecord.email_id.in_(eids))
                    .all()
                )
                analyzer = ThreatGraphAnalyzer()
                analyzer.build_from_records(
                    email_rows=[
                        {
                            "email_id": e.email_id,
                            "sender": e.sender,
                            "sender_domain": e.sender_domain,
                            "label": e.label,
                        }
                        for e in phish_emails
                    ],
                    url_rows=[
                        {"email_id": u.email_id, "url": u.url, "domain": u.domain}
                        for u in urls
                    ],
                    campaign_links=[
                        {
                            "email_id": ce.email_id,
                            "campaign_id": c.campaign_id,
                            "campaign_name": c.campaign_name,
                            "similarity": ce.similarity,
                        }
                        for ce, c in links
                    ],
                )
                return {"source": "postgresql", **analyzer.export_subgraph(max_nodes=max_nodes)}

    fallback_file = EVALUATION_DIR / "threat_graph.json"
    if fallback_file.exists():
        data = json.loads(fallback_file.read_text(encoding="utf-8"))
        return {"source": "artifact", **data}

    return {"source": "empty", "nodes": [], "edges": [], "analytics": {}}
