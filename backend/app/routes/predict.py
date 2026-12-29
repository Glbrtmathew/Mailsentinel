"""Prediction endpoints (/predict and /predict/batch)."""

from fastapi import APIRouter, HTTPException

from backend.app.database.session import get_db_engine, get_session_factory, is_db_available
from backend.app.schemas.api_schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)
from backend.app.services.prediction_service import get_prediction_service

router = APIRouter(tags=["prediction"])


def _optional_db_session(persist: bool):
    if not persist or not is_db_available():
        return None
    factory = get_session_factory(get_db_engine())
    return factory()


@router.post("/predict", response_model=PredictResponse)
def predict_email(request: PredictRequest) -> PredictResponse:
    service = get_prediction_service()
    db = _optional_db_session(request.persist)
    try:
        return service.predict_one(request, db=db)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if db is not None:
            db.close()


@router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    service = get_prediction_service()
    need_db = any(item.persist for item in request.emails)
    db = _optional_db_session(need_db)
    try:
        results = [service.predict_one(item, db=db) for item in request.emails]
        return BatchPredictResponse(count=len(results), results=results)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if db is not None:
            db.close()
