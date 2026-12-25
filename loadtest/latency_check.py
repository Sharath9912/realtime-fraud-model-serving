"""Latency check for the /score endpoint.

Sends a batch of sample transactions through the FastAPI app in-process
(Starlette TestClient, so no network or running server is involved) and
reports how long each /score call takes: p50, p95, mean and max.

In-process timing measures the app + feature pipeline + model cost,
which is the part this project controls. A real deployment adds network
and server overhead on top.

Usage:
    PYTHONPATH=src python loadtest/latency_check.py [num_requests]
"""
from __future__ import annotations

import sys
import time

from fastapi.testclient import TestClient

from fraud_serving.api import app

# A small rotation of representative payloads: everyday transactions
# plus a couple of high-risk shapes, so the timing covers both paths.
SAMPLE_PAYLOADS = [
    {"amount": 42.50, "hour": 14, "country": "US",
     "merchant_category": "grocery", "device_age_days": 400,
     "txn_count_24h": 3},
    {"amount": 129.99, "hour": 10, "country": "US",
     "merchant_category": "retail", "device_age_days": 210,
     "txn_count_24h": 5},
    {"amount": 4999.00, "hour": 3, "country": "RU",
     "merchant_category": "electronics", "device_age_days": 1,
     "txn_count_24h": 18},
    {"amount": 75.25, "hour": 20, "country": "US",
     "merchant_category": "restaurant", "device_age_days": 640,
     "txn_count_24h": 2},
    {"amount": 2500.00, "hour": 2, "country": "NG",
     "merchant_category": "gift_cards", "device_age_days": 0,
     "txn_count_24h": 25},
]


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile of a list of numbers."""
    ordered = sorted(values)
    rank = max(1, int(round(pct / 100 * len(ordered))))
    return ordered[min(rank, len(ordered)) - 1]


def run_check(num_requests: int = 200) -> dict:
    client = TestClient(app)
    # Warm-up call: the first /score loads the model artifact from disk,
    # and that one-time cost should not pollute the steady-state numbers.
    client.post("/score", json=SAMPLE_PAYLOADS[0])

    timings_ms: list[float] = []
    for i in range(num_requests):
        payload = SAMPLE_PAYLOADS[i % len(SAMPLE_PAYLOADS)]
        start = time.perf_counter()
        response = client.post("/score", json=payload)
        timings_ms.append((time.perf_counter() - start) * 1000)
        assert response.status_code == 200, response.text

    return {
        "requests": num_requests,
        "p50_ms": percentile(timings_ms, 50),
        "p95_ms": percentile(timings_ms, 95),
        "mean_ms": sum(timings_ms) / len(timings_ms),
        "max_ms": max(timings_ms),
    }


def main() -> None:
    num_requests = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    results = run_check(num_requests)
    print(f"/score latency over {results['requests']} requests (in-process):")
    print(f"  p50  {results['p50_ms']:.2f} ms")
    print(f"  p95  {results['p95_ms']:.2f} ms")
    print(f"  mean {results['mean_ms']:.2f} ms")
    print(f"  max  {results['max_ms']:.2f} ms")


if __name__ == "__main__":
    main()
