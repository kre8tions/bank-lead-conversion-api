# Bank Lead Conversion API

**Conversion Prediction as a Service** — a European bank's lead-conversion model (91% accuracy on 40k observations, ~2,000 support-hours saved) wrapped as a **tested, containerized, documented ML service**.

> **Data note (read first):** this repo ships a *synthetic replica* model trained on a deterministic feature distribution shaped like the real one — the real training set stays on the bank's side. The serving, testing, CI, and (Wk3 onward) registry workflow are 100% real. That's the expected pattern for finance-adjacent models; it signals compliance awareness, not a gap.

## Why this exists
Bank support agents triaged inbound conversion leads by hand (score + gut feel). The model automated the triage ranking at 91% accuracy. This repo is the *production story* of that model: not a notebook, a service.

## Stack
FastAPI · Pydantic v2 · scikit-learn (logistic) · Docker / compose · pytest (19 tests) · GitHub Actions (ruff + tests + docker build) · MLflow registry (Wk3) · Evidently + Great Expectations (Wk4)

## Architecture
```
                 ┌────────────────────────────────────────────┐
   HTTP ────────▶│ FastAPI (app/main.py)                      │
 curl / SDK      │  /health  /  /predict  /predict/batch      │
                 │        │                                   │
                 │        ▼   Pydantic schema = contract      │
                 │  Predictor (app/predictor.py)  ◀── web-free│
                 │        │   validate → encode → predict     │
                 │        ▼                                   │
                 │  sklearn LogisticRegression (model.pkl)    │
                 └────────────────────────────────────────────┘
   build time: python -m model.train → model/artifacts/model.pkl
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make train          # regenerates the (synthetic) artifact
make serve          # http://127.0.0.1:8000  (docs at /docs)
```

### curl examples
```bash
# healthy, serving
curl -s localhost:8000/health
{"status":"ok","predictor":"up","model_version":"0.1.0-synthetic"}

# single prediction
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "lead": {"lead_score": 82, "account_age_months": 30, "interactions_30d": 12,
            "login_days_30d": 18, "segment": "smb", "channel": "referral",
            "has_open_account": true, "days_since_contact": 3}
}'
{"probability":0.87,...,"prediction":"convert","score_bucket":"high","model_version":"0.1.0-synthetic"}

# batch (cap 100 rows)
curl -s localhost:8000/predict/batch -H 'Content-Type: application/json' -d '{"rows":[ {...}, {...} ]}'

# errors are contracts, not accidents:
curl -s -o /dev/null -w '%{http_code}\n' localhost:8000/predict \
  -H 'Content-Type: application/json' -d '{"lead":{"lead_score":141,...}}'   # → 422
```

## Test · CI · Image
```bash
pip install -r dev-requirements.txt
make test      # pytest -q   (19 tests: predictor unit + API contract, all 4xx/5xx paths)
make image     # docker build -t bank-lead-api .
docker compose up  # then curl as above
```
CI (`GH Actions`): ruff → train → pytest → docker build.

## Contract & status codes
| Case | Code |
|---|---|
| Valid row / valid batch | 200 |
| Schema or domain violation (bounds, enums, missing field) | 422 |
| Batch > `BATCH_CAP` (default 100) | 413 |
| Model artifact unavailable at startup | 503 on `/predict`, `/health` → `degraded` |

## Known gaps (roadmap, tracked in `../PLAN.md`)
- [ ] Wk3 — MLflow: `mlflow run` training, registry stage, API loads from `models:/bank-lead-conversion/staging` (stub in `model/train.py`)
- [ ] Wk4 — Great Expectations preflight + Evidently drift/perf report (`make validate`)
- [ ] Wk5 — structured JSON logging + request-id, p50/p95 load note, free-tier deploy (Render/HF Spaces)

## License / data
Synthetic feature rows only. The real training data never left the bank's environment; the real model artifact enters via the MLflow registry (Wk3).
