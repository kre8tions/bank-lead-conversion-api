"""API tests: happy path, every 4xx/5xx contract, batch behavior."""
from __future__ import annotations

import copy

LEAD = {
    "lead_score": 62.0,
    "account_age_months": 18.0,
    "interactions_30d": 7.0,
    "login_days_30d": 12,
    "segment": "smb",
    "channel": "digital",
    "has_open_account": True,
    "days_since_contact": 9.0,
}


def test_root_identifies_service(client) -> None:
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "bank-lead-conversion-api" and body["predictor"] == "up"


def test_health_ok(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["predictor"] == "up"
    assert r.json()["model_version"]


def test_health_degraded_when_model_missing(down_client) -> None:
    r = down_client.get("/health")
    assert r.json()["status"] == "degraded" and r.json()["predictor"] == "down"
    assert r.json()["model_version"] is None


def test_predict_returns_conformant_out(client) -> None:
    r = client.post("/predict", json={"lead": LEAD})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["prediction"] in {"convert", "not_convert"}
    assert body["score_bucket"] in {"low", "mid", "high"}
    assert body["model_version"]


def test_predict_422_out_of_range(client) -> None:
    r = client.post("/predict", json={"lead": {**LEAD, "lead_score": 101.0}})
    assert r.status_code == 422
    assert "lead_score" in r.text


def test_predict_422_bad_enum(client) -> None:
    r = client.post("/predict", json={"lead": {**LEAD, "channel": "carrier-pigeon"}})
    assert r.status_code == 422


def test_predict_503_when_model_down(down_client) -> None:
    assert down_client.post("/predict", json={"lead": LEAD}).status_code == 503


def test_predict_batch_ok(client) -> None:
    rows = [copy.deepcopy(LEAD) for _ in range(3)]
    rows[1]["lead_score"] = 12.0
    r = client.post("/predict/batch", json={"rows": rows})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3 and len(body["results"]) == 3


def test_predict_batch_413_over_cap(client) -> None:
    rows = [copy.deepcopy(LEAD) for _ in range(101)]
    r = client.post("/predict/batch", json={"rows": rows})
    assert r.status_code == 413


def test_predict_batch_422_empty(client) -> None:
    r = client.post("/predict/batch", json={"rows": []})
    assert r.status_code == 422


def test_batch_503_when_model_down(down_client) -> None:
    assert down_client.post("/predict/batch", json={"rows": [LEAD]}).status_code == 503


def test_openapi_is_served(client) -> None:
    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    paths = spec.json()["paths"]
    assert "/predict" in paths and "/predict/batch" in paths and "/health" in paths
