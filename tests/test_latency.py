"""Tests for the loadtest latency helpers.

The full latency run lives in loadtest/latency_check.py and is meant to
be run as a script; these tests cover its percentile math and check
that a short run completes with sane timings.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "loadtest"))

from latency_check import percentile, run_check  # noqa: E402


def test_percentile_nearest_rank():
    values = [float(x) for x in range(1, 101)]  # 1..100
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile(values, 100) == 100.0


def test_percentile_single_value():
    assert percentile([7.5], 50) == 7.5
    assert percentile([7.5], 95) == 7.5


def test_run_check_small_batch():
    results = run_check(num_requests=10)
    assert results["requests"] == 10
    assert results["p50_ms"] > 0
    assert results["p95_ms"] >= results["p50_ms"]
    assert results["max_ms"] >= results["p95_ms"]
