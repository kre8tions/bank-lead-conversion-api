"""Training entrypoint: `python -m model.train`.

Produces `model/artifacts/model.pkl` + `model_info.json`.

- Prefers `data/leads.csv` (columns = FEATURE_ORDER + `convert`) when present.
- Otherwise trains a SYNTHETIC-REPLICA model (deterministic seed) so the
  repo is fully reproducible. In Wk3 this artifact is replaced by the real
  model pulled from the MLflow registry (`USE_MLFLOW=1` enables the hook).
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.model_selection import train_test_split

from app.predictor import CHANNEL_MAP, FEATURE_ORDER, SEGMENT_MAP

logger = logging.getLogger(__name__)

VERSION = "0.1.0-synthetic"
SEED = 42


def build_synthetic(n: int = 50_000, seed: int = SEED) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    lead_score = np.clip(rng.normal(50, 18, n), 0, 100)
    account_age_months = np.clip(rng.normal(24, 12, n), 0, 600)
    interactions_30d = np.clip(rng.poisson(6, n), 0, 500).astype(float)
    login_days_30d = rng.integers(0, 31, n)
    segment = rng.choice(list(SEGMENT_MAP), n, p=[0.55, 0.35, 0.10])
    channel = rng.choice(list(CHANNEL_MAP), n, p=[0.30, 0.35, 0.25, 0.10])
    has_open_account = (rng.random(n) < 0.35).astype(int)
    days_since_contact = np.clip(rng.exponential(40, n), 0, 3650)

    logit = (-6.0
             + 0.045 * lead_score
             + 0.006 * account_age_months
             + 0.030 * interactions_30d
             + 0.070 * login_days_30d
             + 0.55 * has_open_account
             - 0.0016 * days_since_contact
             + np.where(segment == "corporate", 0.35, 0.0)
             + np.where(segment == "retail", -0.18, 0.0)
             + np.where(channel == "referral", 0.30, 0.0)
             + rng.normal(0, 0.18, n))
    p = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "lead_score": lead_score.round(2),
        "account_age_months": account_age_months.round(1),
        "interactions_30d": interactions_30d,
        "login_days_30d": login_days_30d,
        "segment": segment,
        "channel": channel,
        "has_open_account": has_open_account,
        "days_since_contact": days_since_contact.round(1),
    })
    return df, pd.Series(y, name="convert")


def _to_design(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        df["lead_score"].astype(float).to_numpy(),
        df["account_age_months"].astype(float).to_numpy(),
        df["interactions_30d"].astype(float).to_numpy(),
        df["login_days_30d"].astype(float).to_numpy(),
        df["segment"].map(SEGMENT_MAP).astype(float).to_numpy(),
        df["channel"].map(CHANNEL_MAP).astype(float).to_numpy(),
        df["has_open_account"].astype(int).astype(float).to_numpy(),
        df["days_since_contact"].astype(float).to_numpy(),
    ])


def train_and_save(out_dir: str | Path, n: int = 50_000, seed: int = SEED) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path("data") / "leads.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        y = df.pop("convert")
        logger.info("training on real data: %s (%d rows)", csv_path, len(df))
    else:
        df, y = build_synthetic(n=n, seed=seed)
        logger.info("data/leads.csv not found — training on synthetic replica (n=%d)", len(df))

    x = _to_design(df)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y.to_numpy(), test_size=0.2, random_state=seed)
    model = LogisticRegression(max_iter=2000)
    model.fit(x_tr, y_tr)
    acc = float(accuracy_score(y_te, model.predict(x_te)))
    pr_auc = float(average_precision_score(y_te, model.predict_proba(x_te)[:, 1]))
    logger.info("eval: accuracy=%.4f pr_auc=%.4f base_rate=%.3f", acc, pr_auc, float(y.mean()))

    model_path = out_dir / "model.pkl"
    joblib.dump(model, model_path)
    (out_dir / "model_info.json").write_text(json.dumps({
        "version": VERSION,
        "n_features": len(FEATURE_ORDER),
        "feature_order": FEATURE_ORDER,
        "evaluation": {"accuracy": round(acc, 4), "pr_auc": round(pr_auc, 4),
                       "base_rate": round(float(y.mean()), 4)},
        "trained_at": datetime.now(UTC).isoformat(),
        "note": "synthetic replica — replace via MLflow registry (Wk3)",
    }, indent=2))
    logger.info("saved %s", model_path)
    return model_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    out = train_and_save(Path("model") / "artifacts")
    # Wk3 hook: when MLflow is installed and enabled, log + register the model.
    use_mlflow = False  # placeholder; enabled in Wk3
    if use_mlflow:  # pragma: no cover
        mlflow_log_and_register(out)


def mlflow_log_and_register(model_path: Path) -> None:  # pragma: no cover
    """Enabled in Week 3. Kept as a stub so Wk1 CI never needs mlflow."""
    import mlflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.log_artifact(str(model_path), artifact_path="artifacts")
    logger.info("mlflow: logged artifact (registry wiring lands in Wk3)")


if __name__ == "__main__":
    main()
