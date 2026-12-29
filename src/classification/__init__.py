"""TF-IDF, Logistic Regression, XGBoost, BERT, and evaluation modules."""

from src.classification.evaluator import compare_models, compute_metrics, save_evaluation_report
from src.classification.logistic_regression import LogisticRegressionPhishingModel
from src.classification.tfidf import TfidfFeaturePipeline
from src.classification.xgboost_model import XGBoostPhishingModel

__all__ = [
    "LogisticRegressionPhishingModel",
    "TfidfFeaturePipeline",
    "XGBoostPhishingModel",
    "compare_models",
    "compute_metrics",
    "save_evaluation_report",
]
