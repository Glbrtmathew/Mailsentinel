"""Centralized configuration for MailSentinel loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default_rel: str) -> Path:
    raw = os.getenv(env_var, default_rel)
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


APP_NAME: str = os.getenv("APP_NAME", "MailSentinel")
APP_ENV: str = os.getenv("APP_ENV", "development")
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))

DATA_PATH: Path = _resolve_path("DATASET_PATH", "data/dataset.csv")
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = _resolve_path("MODELS_DIR", "models")
METADATA_DIR: Path = _resolve_path("METADATA_DIR", "models/metadata")
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EVALUATION_DIR: Path = REPORTS_DIR / "evaluation"

MIN_WORD_COUNT: int = int(os.getenv("MIN_WORD_COUNT", "10"))

POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT: int = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB: str = os.getenv("POSTGRES_DB", "mailsentinel")
POSTGRES_USER: str = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "postgres")

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
)

DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "xgboost")
BERT_MODEL_NAME: str = os.getenv("BERT_MODEL_NAME", "distilbert-base-uncased")
SPACY_MODEL: str = os.getenv("SPACY_MODEL", "en_core_web_sm")

RISK_ALLOW_MAX: float = float(os.getenv("RISK_ALLOW_MAX", "39"))
RISK_FLAG_MAX: float = float(os.getenv("RISK_FLAG_MAX", "74"))

API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
API_BASE_URL: str = os.getenv("API_BASE_URL", f"http://localhost:{API_PORT}")


def ensure_directories() -> None:
    """Create standard project output directories if they do not exist."""
    for directory in (
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        METADATA_DIR,
        FIGURES_DIR,
        EVALUATION_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
