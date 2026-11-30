"""Unit tests for Predictor (no web layer involved — the Wk2 rule)."""
from __future__ import annotations

import pytest

from app.predictor import FEATURE_ORDER, InputValidationError, Predictor


def test_load_exposes_version_and_features(predictor: Predictor) -> None:
    assert isinstance(predictor.version, str) and predictor.version
    assert len(FEATURE_ORDER) == 8


def test_predict_probability_in_unit_interval(predictor: Predictor, sample_lead: dict) -> None:
    out = predictor.predict(sample_lead)
    assert 0.0 <= out["probability"] <= 1.0


def test_predict_label_mapping_is_consistent(predictor: Predictor, sample_lead: dict) -> None:
    for lead in [
        {**sample_lead, "lead_score": 95, "has_open_account": True, "interactions_30d": 40},
        {**sample_lead, "lead_score": 8, "has_open_account": False, "interactions_30d": 0},
    ]:
        out = predictor.predict(lead)
        assert out["prediction"] == ("convert" if out["probability"] >= 0.5 else "not_convert")


def test_predict_response_fields(predictor: Predictor, sample_lead: dict) -> None:
    out = predictor.predict(sample_lead)
    assert set(out) == {"probability", "prediction", "score_bucket", "model_version"}
    assert out["score_bucket"] in {"low", "mid", "high"}


def test_predict_batch_length(predictor: Predictor, sample_lead: dict) -> None:
    out = predictor.predict_batch([sample_lead] * 3)
    assert out["count"] == 3 and len(out["results"]) == 3
    assert out["model_version"] == predictor.version


def test_unknown_segment_raises(predictor: Predictor, sample_lead: dict) -> None:
    with pytest.raises(InputValidationError, match="segment"):
        predictor.predict({**sample_lead, "segment": "wholesale"})


def test_out_of_range_numeric_raises(predictor: Predictor, sample_lead: dict) -> None:
    with pytest.raises(InputValidationError, match="lead_score"):
        predictor.predict({**sample_lead, "lead_score": 143.0})


def test_missing_field_raises(predictor: Predictor, sample_lead: dict) -> None:
    lead = {k: v for k, v in sample_lead.items() if k != "channel"}
    with pytest.raises(InputValidationError, match="channel"):
        predictor.predict(lead)


def test_empty_batch_raises(predictor: Predictor) -> None:
    with pytest.raises(InputValidationError, match="at least one"):
        predictor.predict_batch([])
