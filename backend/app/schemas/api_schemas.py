"""Pydantic v2 request and response schemas for MailSentinel API."""

from src.config import DEFAULT_MODEL

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200000, description="Raw email body text")
    subject: str | None = Field(default=None, max_length=1000)
    sender: str | None = Field(default=None, max_length=255)
    reply_to: str | None = Field(default=None, max_length=255)
    urls: list[str] | str | None = None
    attachments: list[str] | str | None = None
    model_name: Literal["logreg", "xgboost", "bert"] = Field(default=DEFAULT_MODEL)
    include_explanation: bool = True
    include_entities: bool = True
    persist: bool = False
    source: str = Field(default="realtime_check", max_length=100)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        cleaned = v.replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("Email text cannot be blank.")
        return cleaned


class BatchPredictRequest(BaseModel):
    emails: list[PredictRequest] = Field(..., min_length=1, max_length=200)


class ShapFeatureItem(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["phishing", "legitimate"]


class RiskBreakdown(BaseModel):
    risk_score: float
    model_component: float
    url_component: float
    header_component: float
    attachment_component: float
    campaign_component: float
    reasons: list[str]


class PredictResponse(BaseModel):
    predicted_label: int
    label_name: Literal["legitimate", "phishing"]
    probability: float
    risk_score: float
    action: Literal["allow", "flag", "quarantine"]
    model_name: str
    model_version: str
    latency_ms: float
    risk_breakdown: RiskBreakdown
    explanation: list[ShapFeatureItem] = Field(default_factory=list)
    entities: dict[str, list[str]] = Field(default_factory=dict)
    campaign_match: dict[str, Any] | None = None
    extracted_features: dict[str, Any] = Field(default_factory=dict)
    email_id: int | None = None
    persisted: bool = False
    source: str = "realtime_check"


class BatchPredictResponse(BaseModel):
    count: int
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    loaded_models: list[str]
    version: str = "1.0.0"
