"""Health check endpoint."""

from fastapi import APIRouter

from backend.app.database.session import is_db_available
from backend.app.schemas.api_schemas import HealthResponse
from backend.app.services.prediction_service import get_prediction_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    service = get_prediction_service()
    return HealthResponse(
        status="ok",
        database_connected=is_db_available(),
        loaded_models=service.loaded_model_names(),
    )
