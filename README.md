# Real-Time Fraud Model Serving

A portfolio project that serves a fraud-scoring model the way production
ML platform teams do: **one shared feature pipeline** for training and
serving, experiment tracking with MLflow, and a FastAPI scoring API.

All data is synthetic — generated in code, no real customer data.

## Why this project

In real payment systems, models usually fail from *train/serve skew*:
features computed one way in training and another way online. This project
is built around preventing that — `src/fraud_serving/features.py` is the
single feature implementation used by both the training job and the API.

## Build plan (one step per day)

1. ✅ Project scaffold, synthetic data generator, shared feature module, tests
2. ✅ Model training with scikit-learn + MLflow tracking and model artifact
3. ✅ FastAPI scoring API (`/score`, `/health`) using the shared features
4. ✅ API tests + latency check on the scoring path
5. ✅ Dockerfile and docker-compose for the serving app
6. ⬜ GitHub Actions CI (tests on every push), README polish

## Scoring latency

Measured with `loadtest/latency_check.py` — 200 sample transactions
through the app in-process (TestClient, so this is app + feature
pipeline + model time, without network overhead):

- **p50: 14.4 ms**
- **p95: 53 ms**
- mean: 22.5 ms

Measured 25 Dec 2026 on a small shared dev VM; a real deployment adds
network and server overhead on top.

## Run what exists today

```bash
python -m src.fraud_serving.data_generator   # writes data/transactions.csv
pytest                                        # generator + feature tests
PYTHONPATH=src python loadtest/latency_check.py   # /score latency check
```

## Run with Docker

```bash
docker compose up --build   # serves the API on http://localhost:8000
curl http://localhost:8000/health
```

The image is `python:3.12-slim` with the app code and the trained model
artifact (`artifacts/model.joblib`) baked in, running uvicorn as a
non-root user. `docker-compose.yml` adds a `/health` healthcheck.

## Layout

- `src/fraud_serving/data_generator.py` — synthetic transactions with realistic fraud patterns
- `src/fraud_serving/features.py` — shared feature engineering (training + serving)
- `loadtest/latency_check.py` — in-process latency check for `/score` (p50/p95)
- `Dockerfile`, `docker-compose.yml` — container packaging for the API
- `tests/` — pytest suite
- `artifacts/` — trained model + metrics from the training step
