"""TF-IDF n-gram vectorizer wrapper with persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import MODELS_DIR


class TfidfFeaturePipeline:
    """Configurable TF-IDF n-gram vectorizer for email text classification."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int = 30000,
        min_df: int = 3,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
    ) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-zA-Z0-9_<>]{2,}\b",
        )

    def fit_transform(self, texts: Iterable[str]) -> csr_matrix:
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts: Iterable[str]) -> csr_matrix:
        return self.vectorizer.transform(texts)

    def get_feature_names(self) -> list[str]:
        return self.vectorizer.get_feature_names_out().tolist()

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else MODELS_DIR / "tfidf_vectorizer.joblib"
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "TfidfFeaturePipeline":
        target = Path(path) if path else MODELS_DIR / "tfidf_vectorizer.joblib"
        return joblib.load(target)
