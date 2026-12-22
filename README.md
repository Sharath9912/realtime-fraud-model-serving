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
2. ⬜ Model training with scikit-learn + MLflow tracking and model artifact
3. ⬜ FastAPI scoring API (`/score`, `/health`) using the shared features
4. ⬜ API tests + latency check on the scoring path
5. ⬜ Dockerfile and docker-compose for the serving app
6. ⬜ GitHub Actions CI (tests on every push), README polish

## Run what exists today

```bash
python -m src.fraud_serving.data_generator   # writes data/transactions.csv
pytest                                        # generator + feature tests
```

## Layout

- `src/fraud_serving/data_generator.py` — synthetic transactions with realistic fraud patterns
- `src/fraud_serving/features.py` — shared feature engineering (training + serving)
- `tests/` — pytest suite
- `docker/`, `loadtest/`, `artifacts/` — added in later steps
