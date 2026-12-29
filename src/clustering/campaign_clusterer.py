"""Phishing campaign discovery via TF-IDF + SVD embeddings and KMeans/HDBSCAN clustering."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hdbscan
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.config import MODELS_DIR, RANDOM_SEED


class CampaignClusterer:
    """Discovers coordinated phishing campaigns and assigns new emails to active campaigns."""

    def __init__(
        self,
        method: str = "kmeans",
        n_components: int = 50,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.method = method.lower()
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9,
            stop_words="english",
            sublinear_tf=True,
        )
        self.svd: TruncatedSVD | None = None
        self.cluster_model: Any = None
        self.centroids_: np.ndarray | None = None
        self.cluster_ids_: list[int] = []
        self.campaigns_summary_: list[dict[str, Any]] = []
        self.silhouette_score_: float | None = None

    def _embed(self, texts: list[str], fit: bool = False) -> tuple[Any, np.ndarray]:
        if fit:
            tfidf_mat = self.vectorizer.fit_transform(texts)
            n_comp = min(self.n_components, max(2, min(tfidf_mat.shape) - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            dense = self.svd.fit_transform(tfidf_mat)
        else:
            tfidf_mat = self.vectorizer.transform(texts)
            assert self.svd is not None
            dense = self.svd.transform(tfidf_mat)
        return tfidf_mat, normalize(dense)

    def find_optimal_kmeans(
        self,
        embeddings: np.ndarray,
        k_range: range = range(4, 15),
    ) -> tuple[int, dict[int, float]]:
        """Evaluate silhouette scores across candidate cluster counts."""
        n_samples = len(embeddings)
        sample_size = min(n_samples, 4000)
        scores: dict[int, float] = {}
        for k in k_range:
            if k >= n_samples:
                continue
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init="auto")
            labels = km.fit_predict(embeddings)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(embeddings, labels, sample_size=sample_size, random_state=self.random_state))
            scores[k] = score
        if not scores:
            return 2, {2: 0.0}
        best_k = max(scores, key=lambda x: scores[x])
        return best_k, scores

    def fit_predict(
        self,
        df: pd.DataFrame,
        text_col: str = "clean_text",
        n_clusters: int | None = None,
        min_cluster_size: int = 25,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Cluster phishing emails into campaigns and generate campaign metadata."""
        texts = df[text_col].fillna("").astype(str).tolist()
        if len(texts) < 4:
            raise ValueError("Need at least 4 phishing emails to form campaigns.")

        tfidf_mat, embeddings = self._embed(texts, fit=True)

        if self.method == "hdbscan":
            self.cluster_model = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=5,
                metric="euclidean",
            )
            labels = self.cluster_model.fit_predict(embeddings)
        elif self.method == "dbscan":
            self.cluster_model = DBSCAN(eps=0.55, min_samples=max(5, min_cluster_size // 3), metric="cosine")
            labels = self.cluster_model.fit_predict(embeddings)
        else:
            k = n_clusters
            if k is None:
                k, _ = self.find_optimal_kmeans(embeddings, k_range=range(5, min(16, len(texts))))
            self.cluster_model = KMeans(n_clusters=k, random_state=self.random_state, n_init="auto")
            labels = self.cluster_model.fit_predict(embeddings)

        unique_clusters = sorted(c for c in set(labels) if c != -1)
        valid_mask = labels != -1
        if len(unique_clusters) >= 2 and valid_mask.sum() > len(unique_clusters):
            self.silhouette_score_ = float(
                silhouette_score(
                    embeddings[valid_mask],
                    labels[valid_mask],
                    sample_size=min(4000, int(valid_mask.sum())),
                    random_state=self.random_state,
                )
            )

        # Compute centroids for each cluster (works uniformly for KMeans, HDBSCAN, DBSCAN)
        centroids: list[np.ndarray] = []
        self.cluster_ids_ = unique_clusters
        for cid in unique_clusters:
            centroid = embeddings[labels == cid].mean(axis=0)
            norm = np.linalg.norm(centroid)
            centroids.append(centroid / norm if norm > 0 else centroid)
        self.centroids_ = np.vstack(centroids) if centroids else np.empty((0, embeddings.shape[1]))

        # Compute similarity of each email to its assigned cluster centroid
        similarities = np.zeros(len(texts), dtype=float)
        if len(unique_clusters) > 0:
            cid_to_row = {cid: idx for idx, cid in enumerate(unique_clusters)}
            sim_mat = cosine_similarity(embeddings, self.centroids_)
            for i, cid in enumerate(labels):
                if cid in cid_to_row:
                    similarities[i] = float(np.clip(sim_mat[i, cid_to_row[cid]], 0.0, 1.0))

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        now_iso = datetime.now(timezone.utc)
        campaigns: list[dict[str, Any]] = []
        for cid in unique_clusters:
            mask = labels == cid
            size = int(mask.sum())
            mean_tfidf = np.asarray(tfidf_mat[mask].mean(axis=0)).ravel()
            top_idx = np.argsort(mean_tfidf)[-8:][::-1]
            top_terms = [
                str(feature_names[i])
                for i in top_idx
                if feature_names[i] not in {"url", "email", "num"}
            ][:5]
            if not top_terms:
                top_terms = [str(feature_names[i]) for i in top_idx[:5]]

            domains_list: list[str] = []
            if "top_domains_list" in df.columns:
                for doms in df.loc[mask, "top_domains_list"]:
                    if isinstance(doms, list):
                        domains_list.extend(doms)
            elif "sender_domain" in df.columns:
                domains_list.extend(df.loc[mask, "sender_domain"].dropna().astype(str).tolist())

            top_domains = [d for d, _ in Counter(domains_list).most_common(5)]
            label_title = " / ".join(t.title() for t in top_terms[:3]) or f"Cluster {cid}"

            campaigns.append(
                {
                    "cluster_id": int(cid),
                    "campaign_name": f"Campaign-{int(cid) + 1:02d}: {label_title}",
                    "cluster_method": self.method,
                    "size": size,
                    "top_terms": top_terms,
                    "top_domains": top_domains,
                    "first_seen": now_iso,
                    "last_seen": now_iso,
                }
            )

        self.campaigns_summary_ = campaigns
        assigned_df = df.copy()
        assigned_df["cluster_id"] = labels
        assigned_df["similarity"] = np.round(similarities, 4)
        return assigned_df, campaigns

    def match_email(self, clean_text: str, min_similarity: float = 0.45) -> dict[str, Any] | None:
        """Match a single incoming email against known campaign centroids."""
        if self.centroids_ is None or len(self.centroids_) == 0 or self.svd is None:
            return None
        _, emb = self._embed([clean_text], fit=False)
        sims = cosine_similarity(emb, self.centroids_)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim < min_similarity:
            return None
        summary = self.campaigns_summary_[best_idx]
        return {
            "cluster_id": summary["cluster_id"],
            "campaign_name": summary["campaign_name"],
            "similarity": round(best_sim, 4),
            "top_terms": summary["top_terms"],
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else MODELS_DIR / "campaign_clusterer.joblib"
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CampaignClusterer":
        target = Path(path) if path else MODELS_DIR / "campaign_clusterer.joblib"
        return joblib.load(target)
