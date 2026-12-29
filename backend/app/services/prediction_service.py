"""Inference orchestration service for MailSentinel API."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any

from sqlalchemy.orm import Session

from backend.app.schemas.api_schemas import PredictRequest, PredictResponse, RiskBreakdown, ShapFeatureItem
from src.classification.bert import BertPhishingModel
from src.classification.logistic_regression import LogisticRegressionPhishingModel
from src.classification.tfidf import TfidfFeaturePipeline
from src.classification.xgboost_model import XGBoostPhishingModel, combine_tfidf_and_structured
from src.clustering.campaign_clusterer import CampaignClusterer
from src.config import MODELS_DIR
from src.data.db import (
    CampaignEmailRecord,
    CampaignRecord,
    EmailFeatureRecord,
    EmailRecord,
    PredictionRecord,
    UrlRecord,
)
from src.explainability.shap_explainer import ShapExplainer
from src.feature_engineering.pipeline import NUMERIC_FEATURE_COLUMNS, FeatureExtractor
from src.intelligence.response_engine import EmailResponseEngine
from src.intelligence.risk_scorer import RiskScorer
from src.ner.entity_extractor import EntityExtractor
from src.preprocessing.text_cleaner import clean_text, compute_text_hash, is_short_email


class PredictionService:
    """Manages loaded ML artifacts and runs end-to-end phishing intelligence inference."""

    def __init__(self) -> None:
        self.feature_extractor = FeatureExtractor()
        self.risk_scorer = RiskScorer()
        self.response_engine = EmailResponseEngine()
        self.shap_explainer = ShapExplainer()

        self.tfidf: TfidfFeaturePipeline | None = None
        self.logreg: LogisticRegressionPhishingModel | None = None
        self.xgboost: XGBoostPhishingModel | None = None
        self.bert: BertPhishingModel | None = None
        self.clusterer: CampaignClusterer | None = None
        self.ner: EntityExtractor | None = None

    def load_artifacts(self) -> list[str]:
        """Load available trained models from models/ directory."""
        loaded: list[str] = []

        tfidf_path = MODELS_DIR / "tfidf_vectorizer.joblib"
        if tfidf_path.exists():
            self.tfidf = TfidfFeaturePipeline.load(tfidf_path)

        logreg_path = MODELS_DIR / "logreg_model.joblib"
        if logreg_path.exists():
            self.logreg = LogisticRegressionPhishingModel.load(logreg_path)
            loaded.append("logreg")

        xgb_path = MODELS_DIR / "xgboost_model.joblib"
        if xgb_path.exists():
            self.xgboost = XGBoostPhishingModel.load(xgb_path)
            loaded.append("xgboost")

        bert_dir = MODELS_DIR / "bert_phishing"
        if bert_dir.exists() and (bert_dir / "config.json").exists():
            self.bert = BertPhishingModel.load(bert_dir)
            loaded.append("bert")

        cluster_path = MODELS_DIR / "campaign_clusterer.joblib"
        if cluster_path.exists():
            self.clusterer = CampaignClusterer.load(cluster_path)

        if self.ner is None:
            self.ner = EntityExtractor()

        return loaded

    def loaded_model_names(self) -> list[str]:
        names: list[str] = []
        if self.logreg is not None:
            names.append("logreg")
        if self.xgboost is not None:
            names.append("xgboost")
        if self.bert is not None:
            names.append("bert")
        return names

    def predict_one(self, req: PredictRequest, db: Session | None = None) -> PredictResponse:
        """Analyze a single email and return classification, risk score, SHAP, NER, and campaign match."""
        start = time.perf_counter()

        if not self.loaded_model_names():
            self.load_artifacts()

        cleaned = clean_text(req.text)
        features_dict, url_records = self.feature_extractor.extract_single(
            raw_text=req.text,
            clean_text=cleaned,
            subject=req.subject,
            sender=req.sender,
            reply_to=req.reply_to,
            urls=req.urls,
            attachments=req.attachments,
        )

        model_choice = req.model_name
        if model_choice == "bert" and self.bert is None:
            model_choice = "xgboost" if self.xgboost is not None else "logreg"
        if model_choice == "xgboost" and self.xgboost is None:
            model_choice = "logreg"
        if model_choice == "logreg" and self.logreg is None:
            raise RuntimeError("No trained models found in models/. Run training pipeline first.")

        explanation_items: list[ShapFeatureItem] = []
        model_version = "1.0.0"

        if model_choice == "logreg":
            assert self.tfidf is not None and self.logreg is not None
            model_version = self.logreg.model_version
            X_tfidf = self.tfidf.transform([cleaned])
            prob = float(self.logreg.predict_proba(X_tfidf)[0])
            if req.include_explanation:
                exp = self.shap_explainer.explain_logreg(
                    self.logreg.model,
                    X_tfidf,
                    self.tfidf.get_feature_names(),
                    top_k=8,
                )
                explanation_items = [ShapFeatureItem(**item) for item in exp[0]["top_features"]]

        elif model_choice == "xgboost":
            assert self.tfidf is not None and self.xgboost is not None
            model_version = self.xgboost.model_version
            X_tfidf = self.tfidf.transform([cleaned])
            import numpy as np

            struct_vec = np.array([[float(features_dict.get(c, 0.0)) for c in NUMERIC_FEATURE_COLUMNS]], dtype=np.float32)
            X_comb = combine_tfidf_and_structured(X_tfidf, struct_vec)
            prob = float(self.xgboost.predict_proba(X_comb)[0])
            if req.include_explanation:
                f_names = self.xgboost.feature_names or (self.tfidf.get_feature_names() + NUMERIC_FEATURE_COLUMNS)
                exp = self.shap_explainer.explain_xgboost(
                    self.xgboost.model,
                    X_comb,
                    f_names,
                    top_k=8,
                )
                explanation_items = [ShapFeatureItem(**item) for item in exp[0]["top_features"]]

        else:  # bert
            assert self.bert is not None
            model_version = self.bert.model_version
            prob = float(self.bert.predict_proba([req.text[:2000]])[0])
            if req.include_explanation:
                try:
                    raw_exp = self.shap_explainer.explain_bert(self.bert, req.text, top_k=8, max_evals=60)
                    explanation_items = [ShapFeatureItem(**item) for item in raw_exp]
                except Exception:
                    explanation_items = []

        campaign_match = self.clusterer.match_email(cleaned) if self.clusterer is not None else None
        entities_data: dict[str, list[str]] = {}
        if req.include_entities:
            if self.ner is None:
                self.ner = EntityExtractor()
            entities_data = self.ner.extract(req.text)["entities"]

        assessment = self.risk_scorer.score(prob, features_dict, campaign_match=campaign_match)
        decision = self.response_engine.decide(assessment.risk_score)
        predicted_label = int(prob >= 0.5)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        persisted_email_id: int | None = None
        persisted_ok = False
        if req.persist and db is not None:
            persisted_email_id = self._persist_prediction(
                db=db,
                req=req,
                cleaned=cleaned,
                features_dict=features_dict,
                url_records=url_records,
                model_name=model_choice,
                model_version=model_version,
                predicted_label=predicted_label,
                prob=prob,
                risk_score=assessment.risk_score,
                action=decision.action,
                explanation=[e.model_dump() for e in explanation_items],
                latency_ms=latency_ms,
                entities_data=entities_data,
                campaign_match=campaign_match,
            )
            persisted_ok = persisted_email_id is not None

        return PredictResponse(
            predicted_label=predicted_label,
            label_name="phishing" if predicted_label == 1 else "legitimate",
            probability=round(prob, 4),
            risk_score=assessment.risk_score,
            action=decision.action,  # type: ignore[arg-type]
            model_name=model_choice,
            model_version=model_version,
            latency_ms=latency_ms,
            risk_breakdown=RiskBreakdown(**assessment.to_dict()),
            explanation=explanation_items,
            entities=entities_data,
            campaign_match=campaign_match,
            extracted_features={
                k: v
                for k, v in features_dict.items()
                if k in NUMERIC_FEATURE_COLUMNS or k in {"subject", "sender", "sender_domain", "reply_to", "attachment_names"}
            },
            email_id=persisted_email_id,
            persisted=persisted_ok,
            source=req.source,
        )

    @staticmethod
    def _persist_prediction(
        db: Session,
        req: PredictRequest,
        cleaned: str,
        features_dict: dict[str, Any],
        url_records: list[dict[str, Any]],
        model_name: str,
        model_version: str,
        predicted_label: int,
        prob: float,
        risk_score: float,
        action: str,
        explanation: list[dict[str, Any]],
        latency_ms: float,
        entities_data: dict[str, list[str]] | None = None,
        campaign_match: dict[str, Any] | None = None,
    ) -> int:
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        text_hash = compute_text_hash(cleaned)
        existing = db.query(EmailRecord).filter(EmailRecord.text_hash == text_hash).first()
        if existing is None:
            full_features_json = dict(features_dict)
            if entities_data is not None:
                full_features_json["entities"] = entities_data
            full_features_json["is_realtime"] = req.source != "dataset.csv"

            existing = EmailRecord(
                raw_text=req.text,
                clean_text=cleaned,
                subject=features_dict.get("subject"),
                sender=features_dict.get("sender"),
                sender_domain=features_dict.get("sender_domain"),
                reply_to=features_dict.get("reply_to"),
                label=int(predicted_label),  # Mengikuti format dataset: 0 = legitimate, 1 = phishing
                is_short=is_short_email(cleaned),
                text_hash=text_hash,
                source=req.source or "realtime_check",
                created_at=now_utc,
            )
            db.add(existing)
            db.flush()

            db.add(
                EmailFeatureRecord(
                    email_id=existing.email_id,
                    text_length=features_dict.get("text_length"),
                    word_count=features_dict.get("word_count"),
                    num_urls=features_dict.get("num_urls"),
                    num_exclamation=features_dict.get("num_exclamation"),
                    has_urgent_words=features_dict.get("has_urgent_words"),
                    sender_reply_mismatch=features_dict.get("sender_reply_mismatch"),
                    num_attachments=features_dict.get("num_attachments"),
                    risky_attachment=features_dict.get("risky_attachment"),
                    features_json=full_features_json,
                    created_at=now_utc,
                )
            )
            for u in url_records:
                db.add(
                    UrlRecord(
                        email_id=existing.email_id,
                        url=u.get("url"),
                        domain=u.get("domain"),
                        url_length=u.get("url_length"),
                        num_subdomains=u.get("num_subdomains"),
                        is_ip_based=u.get("is_ip_based"),
                        is_shortened=u.get("is_shortened"),
                    )
                )
        else:
            # Perbarui timestamp dan label jika email sebelumnya belum punya label
            if existing.label is None:
                existing.label = int(predicted_label)
            if existing.source == "dataset.csv":
                # Tetap simpan prediksi terbaru tanpa menimpa sumber historis
                pass
            else:
                existing.created_at = now_utc

        db.add(
            PredictionRecord(
                email_id=existing.email_id,
                model_name=model_name,
                model_version=model_version,
                predicted_label=predicted_label,
                probability=prob,
                risk_score=risk_score,
                action=action,
                explanation=explanation,
                latency_ms=latency_ms,
                predicted_at=now_utc,
            )
        )

        # Tautkan ke kampanye jika cocok dan tabel campaigns sudah terisi
        if campaign_match and campaign_match.get("campaign_name"):
            camp = (
                db.query(CampaignRecord)
                .filter(CampaignRecord.campaign_name == campaign_match["campaign_name"])
                .first()
            )
            if camp is not None:
                existing_link = (
                    db.query(CampaignEmailRecord)
                    .filter(
                        CampaignEmailRecord.campaign_id == camp.campaign_id,
                        CampaignEmailRecord.email_id == existing.email_id,
                    )
                    .first()
                )
                if existing_link is None:
                    db.add(
                        CampaignEmailRecord(
                            campaign_id=camp.campaign_id,
                            email_id=existing.email_id,
                            similarity=float(campaign_match.get("similarity", 0.0)),
                        )
                    )
                camp.last_seen = now_utc

        db.commit()
        return int(existing.email_id)


_service_singleton: PredictionService | None = None


def get_prediction_service() -> PredictionService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = PredictionService()
        _service_singleton.load_artifacts()
    return _service_singleton
