"""Request/response schemas for the prediction API (Pydantic v2)."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Segment(str, Enum):
    retail = "retail"
    smb = "smb"
    corporate = "corporate"


class Channel(str, Enum):
    call = "call"
    digital = "digital"
    referral = "referral"
    branch = "branch"


class LeadIn(BaseModel):
    """One applicant/lead row. Field bounds are the contract: anything
    outside is rejected with 422 — the API's first line of defense."""

    lead_score: float = Field(ge=0, le=100, description="CRM lead score.")
    account_age_months: float = Field(ge=0, le=600, description="Months since account opening.")
    interactions_30d: float = Field(ge=0, le=500, description="Contact events in the last 30 days.")
    login_days_30d: int = Field(ge=0, le=30, description="Portal login days in the last 30.")
    segment: Segment
    channel: Channel
    has_open_account: bool = Field(description="Whether an active account already exists.")
    days_since_contact: float = Field(ge=0, le=3650, description="Days since last human contact.")


class PredictRequest(BaseModel):
    lead: LeadIn


class PredictBatchRequest(BaseModel):
    # No max_length here on purpose: >BATCH_CAP must surface as 413
    # (payload-too-large), which is decided in main.py, not by the schema.
    rows: list[LeadIn] = Field(min_length=1)


class PredictOut(BaseModel):
    probability: float = Field(ge=0, le=1, description="P(convert) from the model.")
    prediction: str = Field(description='"convert" if probability >= 0.5, else "not_convert".')
    score_bucket: str = Field(description="low/mid/high tertile-style bucket for routing.")
    model_version: str = Field(description="Tracked model version (MLflow registry in Wk3).")


class HealthStatus(BaseModel):
    status: str = Field(description='"ok" when serving, "degraded" when the model is unavailable.')
    predictor: str = Field(description='"up" | "down".')
    model_version: str | None


class BatchOut(BaseModel):
    count: int
    model_version: str
    results: list[PredictOut]
