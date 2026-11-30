"""Shared fixtures: a real (synthetic) trained artifact, live + degraded apps."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@lru_cache(maxsize=1)
def _train_model() -> Path:
    from model.train import train_and_save

    return train_and_save(Path(__file__).parent / "_artifacts", n=4000)


@pytest.fixture(scope="session")
def model_path() -> Path:
    return _train_model()


@pytest.fixture
def predictor(model_path: Path):
    from app.predictor import Predictor

    return Predictor(model_path)


@pytest.fixture
def client(model_path: Path):
    from app.main import create_app

    app = create_app(model_path=model_path)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def down_client():
    """Real app booted with a missing artifact — exercises the 503/degraded path."""
    from app.main import create_app

    app = create_app(model_path=Path("tests/_artifacts/definitely-missing.pkl"))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_lead() -> dict:
    return {
        "lead_score": 62.0,
        "account_age_months": 18.0,
        "interactions_30d": 7.0,
        "login_days_30d": 12,
        "segment": "smb",
        "channel": "digital",
        "has_open_account": True,
        "days_since_contact": 9.0,
    }
