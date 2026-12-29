"""FastAPI entrypoint for MailSentinel Phishing & BEC Detection API."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes import campaigns, emails, graph, health, metrics, predict
from backend.app.services.prediction_service import get_prediction_service
from src.config import APP_NAME


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_prediction_service()
    yield


app = FastAPI(
    title=f"{APP_NAME} API",
    description="Enterprise AI Phishing & Business Email Compromise (BEC) Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict.router)
app.include_router(emails.router)
app.include_router(campaigns.router)
app.include_router(graph.router)
app.include_router(metrics.router)
