"""Unit tests for NER, Clustering, SHAP, Graph Analytics, Risk Scoring, and Drift Monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.clustering.campaign_clusterer import CampaignClusterer
from src.explainability.shap_explainer import ShapExplainer
from src.graph.threat_graph import ThreatGraphAnalyzer
from src.intelligence.monitoring import compute_ks_drift, compute_psi
from src.intelligence.response_engine import EmailResponseEngine, decide_action
from src.intelligence.risk_scorer import RiskScorer
from src.ner.entity_extractor import EntityExtractor


def test_ner_entity_extractor_bec() -> None:
    ner = EntityExtractor()
    text = (
        "Microsoft Corp requests urgent wire transfer of $48,500.00 for Invoice INV-99482 "
        "to bank account 8842109482 due date: Friday, Dec 4."
    )
    out = ner.extract(text)
    ents = out["entities"]
    assert out["has_financial_entities"] is True
    assert len(ents["MONEY"]) >= 1
    assert "INV-99482" in ents["INVOICE_ID"]
    assert "8842109482" in ents["BANK_ACCOUNT"]


def test_campaign_clusterer_and_match() -> None:
    df = pd.DataFrame(
        {
            "clean_text": [
                "verify your bank account wire transfer invoice payment urgent",
                "urgent invoice payment wire transfer bank account update",
                "wire transfer bank account remittance invoice payment today",
                "reset your microsoft password login credentials security alert",
                "microsoft account password expired click url reset login",
                "security alert microsoft login password verification required",
            ]
        }
    )
    clusterer = CampaignClusterer(method="kmeans", n_components=4)
    assigned, campaigns = clusterer.fit_predict(df, n_clusters=2)
    assert len(campaigns) == 2
    assert len(assigned) == 6
    match = clusterer.match_email("urgent wire transfer bank account invoice payment", min_similarity=0.2)
    assert match is not None
    assert "campaign_name" in match


def test_risk_scorer_and_response_engine() -> None:
    scorer = RiskScorer()
    high_assess = scorer.score(
        phishing_prob=0.92,
        features={
            "has_ip_url": True,
            "has_shortened_url": True,
            "sender_reply_mismatch": True,
            "has_urgent_words": True,
            "risky_attachment": True,
        },
        campaign_match={"campaign_name": "Campaign-01", "similarity": 0.9},
    )
    assert high_assess.risk_score >= 75.0
    assert decide_action(high_assess.risk_score) == "quarantine"

    low_assess = scorer.score(phishing_prob=0.05, features={})
    assert low_assess.risk_score <= 39.0
    assert decide_action(low_assess.risk_score) == "allow"

    engine = EmailResponseEngine(allow_max=39, flag_max=74)
    assert engine.decide(55.0).action == "flag"


def test_threat_graph_analytics() -> None:
    analyzer = ThreatGraphAnalyzer()
    analyzer.build_from_records(
        email_rows=[
            {"email_id": 1, "sender": "a@evil.xyz", "sender_domain": "evil.xyz", "label": 1},
            {"email_id": 2, "sender": "b@evil.xyz", "sender_domain": "evil.xyz", "label": 1},
        ],
        url_rows=[
            {"email_id": 1, "url": "http://evil.xyz/login", "domain": "evil.xyz"},
            {"email_id": 2, "url": "http://evil.xyz/login", "domain": "evil.xyz"},
        ],
        campaign_links=[
            {"email_id": 1, "campaign_id": 1, "campaign_name": "Campaign-01", "similarity": 0.9},
            {"email_id": 2, "campaign_id": 1, "campaign_name": "Campaign-01", "similarity": 0.88},
        ],
    )
    sub = analyzer.export_subgraph(max_nodes=50)
    assert sub["analytics"]["num_nodes"] > 0
    assert sub["analytics"]["num_edges"] > 0
    assert len(sub["analytics"]["top_degree_nodes"]) > 0


def test_shap_and_drift_monitoring(trained_classic_bundle) -> None:
    tfidf, lr, xgb = trained_classic_bundle
    explainer = ShapExplainer()
    X_sample = tfidf.transform(["urgent wire transfer verify bank account"])
    lr_exp = explainer.explain_logreg(lr.model, X_sample, tfidf.get_feature_names(), top_k=5)
    assert len(lr_exp) == 1
    assert "top_features" in lr_exp[0]

    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({"word_count": rng.normal(100, 15, size=300)})
    cur_df = pd.DataFrame({"word_count": rng.normal(250, 25, size=300)})
    psi = compute_psi(ref_df["word_count"].to_numpy(), cur_df["word_count"].to_numpy())
    assert psi > 0.2
    drift = compute_ks_drift(ref_df, cur_df, ["word_count"])
    assert drift[0]["status"] == "drift_detected"
