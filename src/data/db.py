"""SQLAlchemy models, schema initialization, and PostgreSQL persistence helpers."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker
from sqlalchemy.types import JSON

from src.config import DATABASE_URL

SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "schema.sql"


class Base(DeclarativeBase):
    """Declarative base for MailSentinel ORM models."""


# Use JSONB on PostgreSQL and generic JSON on other SQL dialects (e.g., SQLite in tests)
JSONType = JSON().with_variant(JSONB(), "postgresql")


class EmailRecord(Base):
    __tablename__ = "emails"

    email_id = Column(Integer, primary_key=True, autoincrement=True)
    raw_text = Column(Text, nullable=False)
    clean_text = Column(Text)
    subject = Column(Text)
    sender = Column(String(255))
    sender_domain = Column(String(255))
    reply_to = Column(String(255))
    label = Column(SmallInteger)
    is_short = Column(Boolean, default=False)
    text_hash = Column(String(64), unique=True)
    source = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)

    features = relationship("EmailFeatureRecord", back_populates="email", cascade="all, delete-orphan")
    predictions = relationship("PredictionRecord", back_populates="email", cascade="all, delete-orphan")
    urls = relationship("UrlRecord", back_populates="email", cascade="all, delete-orphan")


class EmailFeatureRecord(Base):
    __tablename__ = "email_features"

    feature_id = Column(Integer, primary_key=True, autoincrement=True)
    email_id = Column(Integer, ForeignKey("emails.email_id", ondelete="CASCADE"))
    text_length = Column(Integer)
    word_count = Column(Integer)
    num_urls = Column(Integer)
    num_exclamation = Column(Integer)
    has_urgent_words = Column(Boolean)
    sender_reply_mismatch = Column(Boolean)
    num_attachments = Column(Integer)
    risky_attachment = Column(Boolean)
    features_json = Column(JSONType)
    created_at = Column(DateTime, default=datetime.utcnow)

    email = relationship("EmailRecord", back_populates="features")


class PredictionRecord(Base):
    __tablename__ = "predictions"

    prediction_id = Column(Integer, primary_key=True, autoincrement=True)
    email_id = Column(Integer, ForeignKey("emails.email_id", ondelete="CASCADE"))
    model_name = Column(String(50))
    model_version = Column(String(50))
    predicted_label = Column(SmallInteger)
    probability = Column(Float)
    risk_score = Column(Float)
    action = Column(String(20))
    explanation = Column(JSONType)
    latency_ms = Column(Float)
    predicted_at = Column(DateTime, default=datetime.utcnow)

    email = relationship("EmailRecord", back_populates="predictions")


class UrlRecord(Base):
    __tablename__ = "urls"

    url_id = Column(Integer, primary_key=True, autoincrement=True)
    email_id = Column(Integer, ForeignKey("emails.email_id", ondelete="CASCADE"))
    url = Column(Text)
    domain = Column(String(255))
    url_length = Column(Integer)
    num_subdomains = Column(Integer)
    is_ip_based = Column(Boolean)
    is_shortened = Column(Boolean)

    email = relationship("EmailRecord", back_populates="urls")


class CampaignRecord(Base):
    __tablename__ = "campaigns"

    campaign_id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_name = Column(String(255))
    cluster_method = Column(String(50))
    size = Column(Integer)
    top_terms = Column(JSONType)
    top_domains = Column(JSONType)
    first_seen = Column(DateTime)
    last_seen = Column(DateTime)


class CampaignEmailRecord(Base):
    __tablename__ = "campaign_emails"

    campaign_id = Column(Integer, ForeignKey("campaigns.campaign_id", ondelete="CASCADE"), primary_key=True)
    email_id = Column(Integer, ForeignKey("emails.email_id", ondelete="CASCADE"), primary_key=True)
    similarity = Column(Float)


Index("idx_pred_email", PredictionRecord.email_id)
Index("idx_urls_domain", UrlRecord.domain)
Index("idx_emails_sender_domain", EmailRecord.sender_domain)


def get_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for PostgreSQL (or custom DB URL)."""
    url = database_url or os.getenv("DATABASE_URL") or DATABASE_URL
    return create_engine(url, pool_pre_ping=True, future=True)


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    eng = engine or get_engine()
    return sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine | None = None) -> None:
    """Create all tables and indexes if they do not exist."""
    eng = engine or get_engine()
    Base.metadata.create_all(bind=eng)


def check_db_connection(engine: Engine | None = None) -> bool:
    """Return True if database accepts a lightweight SELECT 1 query."""
    try:
        eng = engine or get_engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def bulk_insert_emails(
    df: pd.DataFrame,
    engine: Engine | None = None,
    chunk_size: int = 2000,
) -> int:
    """Insert preprocessed emails idempotently using text_hash uniqueness."""
    eng = engine or get_engine()
    init_db(eng)

    cols = [
        "raw_text",
        "clean_text",
        "subject",
        "sender",
        "sender_domain",
        "reply_to",
        "label",
        "is_short",
        "text_hash",
        "source",
    ]
    records = df[[c for c in cols if c in df.columns]].where(pd.notnull(df), None).to_dict("records")
    if not records:
        return 0

    inserted = 0
    is_pg = eng.dialect.name == "postgresql"
    with Session(eng) as session:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            if is_pg:
                stmt = pg_insert(EmailRecord.__table__).values(batch)
                stmt = stmt.on_conflict_do_nothing(index_elements=["text_hash"])
                res = session.execute(stmt)
                inserted += int(res.rowcount or 0)
            else:
                existing_hashes = {
                    row[0]
                    for row in session.query(EmailRecord.text_hash)
                    .filter(EmailRecord.text_hash.in_([r["text_hash"] for r in batch if r.get("text_hash")]))
                    .all()
                }
                to_add: list[EmailRecord] = []
                for r in batch:
                    h = r.get("text_hash")
                    if h not in existing_hashes:
                        existing_hashes.add(h)
                        to_add.append(EmailRecord(**r))
                session.add_all(to_add)
                inserted += len(to_add)
        session.commit()
    return inserted


def fetch_email_hash_to_id(engine: Engine | None = None) -> dict[str, int]:
    """Return mapping from text_hash to email_id for all persisted emails."""
    eng = engine or get_engine()
    with Session(eng) as session:
        rows = session.query(EmailRecord.text_hash, EmailRecord.email_id).all()
    return {h: eid for h, eid in rows if h is not None}


def bulk_insert_records(
    model_cls: type[Base],
    records: list[dict[str, Any]],
    engine: Engine | None = None,
    chunk_size: int = 2000,
) -> int:
    """Generic bulk insert helper for email_features, urls, predictions, campaigns."""
    if not records:
        return 0
    eng = engine or get_engine()
    total = 0
    with Session(eng) as session:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            session.bulk_insert_mappings(model_cls, batch)
            total += len(batch)
        session.commit()
    return total
