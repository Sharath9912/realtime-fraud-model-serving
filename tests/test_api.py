from fastapi.testclient import TestClient

from fraud_serving.api import app

client = TestClient(app)

NORMAL_TXN = {
    "amount": 42.50,
    "hour": 14,
    "country": "US",
    "merchant_category": "grocery",
    "device_age_days": 400,
    "txn_count_24h": 2,
}

RISKY_TXN = {
    "amount": 950.00,
    "hour": 2,
    "country": "NG",
    "merchant_category": "electronics",
    "device_age_days": 1,
    "txn_count_24h": 20,
}


def test_health_reports_ok_and_model_loaded():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_score_returns_a_probability():
    response = client.post("/score", json=NORMAL_TXN)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])


def test_risky_transaction_scores_higher_than_normal_one():
    normal = client.post("/score", json=NORMAL_TXN).json()
    risky = client.post("/score", json=RISKY_TXN).json()
    assert risky["fraud_probability"] > normal["fraud_probability"]
    assert risky["is_fraud"] is True


def test_score_rejects_an_invalid_transaction():
    bad = dict(NORMAL_TXN, hour=25)  # hour must be 0-23
    response = client.post("/score", json=bad)
    assert response.status_code == 422
