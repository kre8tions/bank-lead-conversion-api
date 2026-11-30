"""Model loading + prediction logic.

Hard rule: this module imports NO web framework. It receives plain dicts
and returns plain dicts. That keeps it unit-testable, Docker-friendly, and
swappable for a later serving stack — and it's the exact seam tests target.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import joblib
import numpy as np

logger = logging.getLogger(__name__)

# Single source of truth for feature order (train.py must produce the same).
FEATURE_ORDER = [
    "lead_score",
    "account_age_months",
    "interactions_30d",
    "login_days_30d",
    "segment",
    "channel",
    "has_open_account",
    "days_since_contact",
]

VALID_SEGMENTS = {"retail", "smb", "corporate"}
VALID_CHANNELS = {"call", "digital", "referral", "branch"}

# Categorical encodings must match model/train.py.
SEGMENT_MAP = {"retail": 0, "smb": 1, "corporate": 2}
CHANNEL_MAP = {"call": 0, "digital": 1, "referral": 2, "branch": 3}


class InputValidationError(ValueError):
    """Raised when a row is outside the model's trained domain.

    Distinct from pydantic's RequestValidationError so the API layer can
    decide how to surface it (422 + per-field messages is the choice).
    """


class Predictor:
    """Wraps the trained artifact: validates rows, encodes, predicts."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"model artifact not found: {self.model_path}")
        self.model = joblib.load(self.model_path)
        info_path = self.model_path.parent / "model_info.json"
        if info_path.exists():
            info = json.loads(info_path.read_text())
            self.version: str = str(info.get("version", "unknown"))
        else:
            self.version = "unknown"
        logger.info("predictor loaded version=%s from=%s", self.version, self.model_path)

    @staticmethod
    def _validate(lead: dict) -> None:
        errors: list[str] = []
        for field in list(FEATURE_ORDER) + []:
            if field not in lead:
                errors.append(f"missing field: {field}")
        if errors:
            raise InputValidationError("; ".join(errors))

        numeric_bounds = {
            "lead_score": (0, 100),
            "account_age_months": (0, 600),
            "interactions_30d": (0, 500),
            "login_days_30d": (0, 30),
            "days_since_contact": (0, 3650),
        }
        for field, (lo, hi) in numeric_bounds.items():
            v = lead[field]
            try:
                fv = float(v)
            except (TypeError, ValueError):
                errors.append(f"{field} must be numeric, got {v!r}")
                continue
            if not math.isfinite(fv):
                errors.append(f"{field} must be finite, got {v!r}")
            elif fv < lo or fv > hi:
                errors.append(f"{field} must be in [{lo}, {hi}], got {fv}")

        if lead["segment"] not in VALID_SEGMENTS:
            errors.append(f"segment must be one of {sorted(VALID_SEGMENTS)}")
        if lead["channel"] not in VALID_CHANNELS:
            errors.append(f"channel must be one of {sorted(VALID_CHANNELS)}")
        if not isinstance(lead["has_open_account"], (bool, np.bool_)):
            errors.append("has_open_account must be a boolean")

        if errors:
            raise InputValidationError("; ".join(errors))

    @staticmethod
    def _encode(lead: dict) -> np.ndarray:
        return np.array(
            [
                lead["lead_score"],
                lead["account_age_months"],
                lead["interactions_30d"],
                float(lead["login_days_30d"]),
                float(SEGMENT_MAP[lead["segment"]]),
                float(CHANNEL_MAP[lead["channel"]]),
                1.0 if lead["has_open_account"] else 0.0,
                lead["days_since_contact"],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _bucket(p: float) -> str:
        if p < 0.3:
            return "low"
        if p < 0.7:
            return "mid"
        return "high"

    def predict(self, lead: dict) -> dict:
        self._validate(lead)
        x = self._encode(lead).reshape(1, -1)
        probability = float(self.model.predict_proba(x)[0, 1])
        return {
            "probability": probability,
            "prediction": "convert" if probability >= 0.5 else "not_convert",
            "score_bucket": self._bucket(probability),
            "model_version": self.version,
        }

    def predict_batch(self, rows: list[dict]) -> dict:
        if not rows:
            raise InputValidationError("batch must contain at least one row")
        results = [self.predict(row) for row in rows]
        return {"count": len(results), "model_version": self.version, "results": results}
