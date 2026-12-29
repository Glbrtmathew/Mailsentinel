"""Service package exports."""

from backend.app.services.prediction_service import PredictionService, get_prediction_service

__all__ = ["PredictionService", "get_prediction_service"]
