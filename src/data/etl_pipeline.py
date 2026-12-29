"""End-to-end ETL pipeline to provision PostgreSQL and sync historical & real-time telemetry."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from src.config import (
    EVALUATION_DIR,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
    PROCESSED_DATA_DIR,
)
from src.data.db import (
    CampaignEmailRecord,
    CampaignRecord,
    EmailFeatureRecord,
    EmailRecord,
    PredictionRecord,
    UrlRecord,
    bulk_insert_emails,
    bulk_insert_records,
    fetch_email_hash_to_id,
    get_engine,
    init_db,
)
from src.feature_engineering.pipeline import NUMERIC_FEATURE_COLUMNS


def ensure_postgres_database(
    host: str = POSTGRES_HOST,
    port: int = POSTGRES_PORT,
    user: str = POSTGRES_USER,
    password: str = POSTGRES_PASSWORD,
    dbname: str = POSTGRES_DB,
) -> bool:
    """Create the target PostgreSQL database if it does not already exist."""
    safe_user = quote_plus(str(user))
    safe_pass = quote_plus(str(password))
    admin_url = f"postgresql+psycopg2://{safe_user}:{safe_pass}@{host}:{port}/postgres"
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :name"),
            {"name": dbname},
        ).scalar()
        if not exists:
            # Safe identifier quoting
            safe_db = dbname.replace('"', "")
            conn.execute(text(f'CREATE DATABASE "{safe_db}"'))
            return True
    return False


def sync_campaigns_to_db(engine: Engine, hash_to_id: dict[str, int]) -> int:
    """Sync discovered campaigns and email-campaign links into PostgreSQL."""
    camp_json = EVALUATION_DIR / "campaigns_summary.json"
    if not camp_json.exists():
        return 0
    campaigns = json.loads(camp_json.read_text(encoding="utf-8"))
    if not campaigns:
        return 0

    with Session(engine) as session:
        existing_names = {c.campaign_name: c.campaign_id for c in session.query(CampaignRecord).all()}
        for c in campaigns:
            cname = c["campaign_name"]
            if cname not in existing_names:
                rec = CampaignRecord(
                    campaign_name=cname,
                    cluster_method=c.get("cluster_method", "kmeans"),
                    size=int(c.get("size", 0)),
                    top_terms=c.get("top_terms", []),
                    top_domains=c.get("top_domains", []),
                    first_seen=datetime.fromisoformat(c["first_seen"]).replace(tzinfo=None) if c.get("first_seen") else None,
                    last_seen=datetime.fromisoformat(c["last_seen"]).replace(tzinfo=None) if c.get("last_seen") else None,
                )
                session.add(rec)
                session.flush()
                existing_names[cname] = int(rec.campaign_id)
        session.commit()

        # Map cluster_id -> campaign_id
        cluster_to_camp_id = {
            int(c["cluster_id"]): existing_names[c["campaign_name"]]
            for c in campaigns
            if c.get("cluster_id") is not None and c["campaign_name"] in existing_names
        }

        assign_path = PROCESSED_DATA_DIR / "campaign_assignments.parquet"
        if not assign_path.exists() or not cluster_to_camp_id:
            return len(existing_names)

        adf = pd.read_parquet(assign_path)
        existing_pairs = {
            (row[0], row[1]) for row in session.query(CampaignEmailRecord.campaign_id, CampaignEmailRecord.email_id).all()
        }
        to_insert: list[dict[str, Any]] = []
        for row in adf.itertuples(index=False):
            cid = cluster_to_camp_id.get(int(row.cluster_id))
            eid = hash_to_id.get(str(row.text_hash))
            if cid is not None and eid is not None and (cid, eid) not in existing_pairs:
                existing_pairs.add((cid, eid))
                to_insert.append(
                    {
                        "campaign_id": cid,
                        "email_id": eid,
                        "similarity": float(row.similarity),
                    }
                )
        if to_insert:
            bulk_insert_records(CampaignEmailRecord, to_insert, engine=engine)
    return len(existing_names)


def sync_historical_dataset_to_postgres(
    limit: int | None = None,
    engine: Engine | None = None,
) -> dict[str, int]:
    """Run batch ETL from processed Parquet artifacts into the 6 PostgreSQL tables."""
    eng = engine or get_engine()
    init_db(eng)

    scored_path = PROCESSED_DATA_DIR / "emails_scored.parquet"
    feats_path = PROCESSED_DATA_DIR / "email_features.parquet"
    urls_path = PROCESSED_DATA_DIR / "urls.parquet"

    if not scored_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {scored_path}")

    df = pd.read_parquet(scored_path)
    feat_df = pd.read_parquet(feats_path) if feats_path.exists() else pd.DataFrame()
    if limit is not None and limit > 0 and limit < len(df):
        df = df.iloc[:limit].copy()
        if not feat_df.empty:
            feat_df = feat_df.iloc[:limit].copy()

    # Tag historical dataset source consistently
    df["source"] = "dataset.csv"
    inserted_emails = bulk_insert_emails(df, engine=eng)
    hash_to_id = fetch_email_hash_to_id(eng)

    # Insert features & predictions only for newly synced emails (avoid duplicate child rows)
    with Session(eng) as session:
        existing_feat_eids = {r[0] for r in session.query(EmailFeatureRecord.email_id).all()}
        existing_pred_eids = {r[0] for r in session.query(PredictionRecord.email_id).all()}
        existing_url_eids = {r[0] for r in session.query(UrlRecord.email_id).all()}

    feature_records: list[dict[str, Any]] = []
    prediction_records: list[dict[str, Any]] = []
    row_idx_to_eid: dict[int, int] = {}

    has_feats = not feat_df.empty and len(feat_df) == len(df)
    for pos, (orig_idx, row) in enumerate(df.iterrows()):
        eid = hash_to_id.get(str(row["text_hash"]))
        if eid is None:
            continue
        row_idx_to_eid[int(orig_idx)] = eid

        if has_feats and eid not in existing_feat_eids:
            frow = feat_df.iloc[pos]
            fjson: dict[str, Any] = {}
            for col in NUMERIC_FEATURE_COLUMNS:
                if col in frow:
                    val = frow[col]
                    if isinstance(val, (bool, np.bool_)):
                        fjson[col] = bool(val)
                    elif isinstance(val, (int, float, np.integer, np.floating)):
                        fjson[col] = float(val)
                    else:
                        fjson[col] = str(val)
            fjson["is_realtime"] = False
            feature_records.append(
                {
                    "email_id": eid,
                    "text_length": int(frow.get("text_length", 0)),
                    "word_count": int(frow.get("word_count", 0)),
                    "num_urls": int(frow.get("num_urls", 0)),
                    "num_exclamation": int(frow.get("num_exclamation", 0)),
                    "has_urgent_words": bool(frow.get("has_urgent_words", False)),
                    "sender_reply_mismatch": bool(frow.get("sender_reply_mismatch", False)),
                    "num_attachments": int(frow.get("num_attachments", 0)),
                    "risky_attachment": bool(frow.get("risky_attachment", False)),
                    "features_json": fjson,
                }
            )

        if eid not in existing_pred_eids:
            prob = float(row.get("probability", 0.0))
            prediction_records.append(
                {
                    "email_id": eid,
                    "model_name": "xgboost",
                    "model_version": "1.0.0",
                    "predicted_label": int(prob >= 0.5),
                    "probability": prob,
                    "risk_score": float(row.get("risk_score", 0.0)),
                    "action": str(row.get("action", "allow")),
                    "explanation": [],
                    "latency_ms": 0.043,
                }
            )

    inserted_features = bulk_insert_records(EmailFeatureRecord, feature_records, engine=eng)
    inserted_preds = bulk_insert_records(PredictionRecord, prediction_records, engine=eng)

    inserted_urls = 0
    if urls_path.exists():
        udf = pd.read_parquet(urls_path)
        udf = udf[udf["_row_idx"].isin(row_idx_to_eid)]
        url_records: list[dict[str, Any]] = []
        for r_idx, u_val, dom_val, u_len, n_sub, is_ip, is_short in zip(
            udf["_row_idx"],
            udf["url"],
            udf["domain"],
            udf["url_length"],
            udf["num_subdomains"],
            udf["is_ip_based"],
            udf["is_shortened"],
        ):
            eid = row_idx_to_eid.get(int(r_idx))
            if eid is not None and eid not in existing_url_eids:
                url_records.append(
                    {
                        "email_id": eid,
                        "url": str(u_val),
                        "domain": str(dom_val)[:255],
                        "url_length": int(u_len),
                        "num_subdomains": int(n_sub),
                        "is_ip_based": bool(is_ip),
                        "is_shortened": bool(is_short),
                    }
                )
        inserted_urls = bulk_insert_records(UrlRecord, url_records, engine=eng)

    campaigns_count = sync_campaigns_to_db(eng, hash_to_id)
    return {
        "emails_inserted": inserted_emails,
        "features_inserted": inserted_features,
        "predictions_inserted": inserted_preds,
        "urls_inserted": inserted_urls,
        "campaigns_synced": campaigns_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision PostgreSQL database and sync MailSentinel ETL artifacts.")
    parser.add_argument("--limit", type=int, default=10000, help="Max historical rows to sync (0 = all 185k rows)")
    args = parser.parse_args()

    created = ensure_postgres_database()
    print(f"Database '{POSTGRES_DB}': {'created' if created else 'already exists'}")
    limit_val = None if args.limit <= 0 else args.limit
    summary = sync_historical_dataset_to_postgres(limit=limit_val)
    print("ETL Sync Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
