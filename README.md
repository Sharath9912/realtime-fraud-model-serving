# Real-Time Fraud Model Serving

A portfolio project that serves a fraud-scoring model the way production
ML platform teams do: **one shared feature pipeline** for training and
serving, experiment tracking with MLflow, a FastAPI scoring API, Docker
packaging, and CI on every push.

All data is synthetic — generated in code, no real customer data.

## Why this project

In real payment systems, models usually fail from *train/serve skew*:
features computed one way in training and another way online. This project
is built around preventing that — `src/fraud_serving/features.py` is the
single feature implementation used by both the training job and the API.

## Architecture

```
                        ┌─────────────────────────────────────────┐
                        │  features.py — build_features()          │
                        │  (single feature pipeline, 9 features)   │
                        └────────▲────────────────────▲───────────┘
                                 │                    │
   data_generator.py             │                    │
   (synthetic transactions) ──► train.py          api.py (FastAPI)
                                 │                    │
                    HistGradientBoosting        POST /score ──► fraud probability
                    + MLflow tracking           GET  /health ─► liveness + model check
                                 │
                                 ▼
                    artifacts/model.joblib
                    artifacts/metrics.json
```

- **Offline path:** `data_generator.py` creates synthetic transactions
  with realistic fraud patterns (fraud skews to large amounts, night
  hours, foreign countries, new devices, and transaction bursts).
  `train.py` featurizes them with `build_features()`, trains a
  scikit-learn `HistGradientBoostingClassifier`, logs params and metrics
  to MLflow, and saves the model to `artifacts/model.joblib`.
- **Online path:** `api.py` loads that artifact lazily on the first
  `/score` call and caches it. Each request is validated by Pydantic,
  featurized by the *same* `build_features()`, and scored — the response
  is a fraud probability plus an `is_fraud` flag at a 0.5 threshold.
- **Features (9):** `amount`, `hour`, `is_night`, `is_foreign`,
  `is_high_risk_category`, `device_age_days`, `is_new_device`,
  `txn_count_24h`, and `amount_x_velocity` (amount × 24h count).

## Model performance

Held-out test set (2,000 of 10,000 synthetic transactions, stratified):

| Metric | Value |
| --- | --- |
| ROC-AUC | 1.000 |
| Average precision | 1.000 |
| Accuracy | 1.000 |
| Fraud rate in data | 1.87% |

Honest caveat: the synthetic fraud patterns are cleanly separable by
construction, so these scores are perfect in a way real fraud data never
is. They show the pipeline trains and evaluates end to end — they are
not a claim about performance on real transactions.

## Scoring latency

Measured with `loadtest/latency_check.py` — 200 sample transactions
through the app in-process (TestClient, so this is app + feature
pipeline + model time, without network overhead):

- **p50: 14.4 ms**
- **p95: 53 ms**
- mean: 22.5 ms

Measured 25 Dec 2026 on a small shared dev VM; a real deployment adds
network and server overhead on top.

## Try the API

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}

curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"amount": 950.0, "hour": 2, "country": "NG",
       "merchant_category": "electronics", "device_age_days": 1,
       "txn_count_24h": 20}'
# {"fraud_probability":0.9999...,"is_fraud":true,"threshold":0.5}
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src python -m fraud_serving.train     # train + save artifacts/model.joblib
PYTHONPATH=src uvicorn fraud_serving.api:app     # serve on http://localhost:8000
PYTHONPATH=src pytest                            # full test suite
PYTHONPATH=src python loadtest/latency_check.py  # /score latency check
```

## Run with Docker

```bash
docker compose up --build   # serves the API on http://localhost:8000
curl http://localhost:8000/health
```

The image is `python:3.12-slim` with the app code and the trained model
artifact (`artifacts/model.joblib`) baked in, running uvicorn as a
non-root user. `docker-compose.yml` adds a `/health` healthcheck.
Note: the Dockerfile and compose file are committed, and the exact
uvicorn command they run was verified locally — but a full
`docker compose up --build` has not yet been run on a Docker machine
(the dev VM used for this project has no Docker), so treat the
container path as not yet end-to-end verified.

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull
request: install dependencies, train the model artifact (it is
gitignored, so a fresh checkout does not have one), then run the full
pytest suite.

## Layout

- `src/fraud_serving/data_generator.py` — synthetic transactions with realistic fraud patterns
- `src/fraud_serving/features.py` — shared feature engineering (training + serving)
- `src/fraud_serving/train.py` — training + MLflow tracking, writes `artifacts/`
- `src/fraud_serving/api.py` — FastAPI app with `/health` and `/score`
- `loadtest/latency_check.py` — in-process latency check for `/score` (p50/p95)
- `Dockerfile`, `docker-compose.yml` — container packaging for the API
- `.github/workflows/ci.yml` — CI: train artifact, then pytest on push
- `tests/` — pytest suite (data/features, training, API, latency helpers)
- `artifacts/` — trained model + metrics from the training step (gitignored, rebuilt by training)

## Build plan (one step per day)

1. ✅ Project scaffold, synthetic data generator, shared feature module, tests
2. ✅ Model training with scikit-learn + MLflow tracking and model artifact
3. ✅ FastAPI scoring API (`/score`, `/health`) using the shared features
4. ✅ API tests + latency check on the scoring path
5. ✅ Dockerfile and docker-compose for the serving app
6. ✅ GitHub Actions CI (tests on every push), README polish
