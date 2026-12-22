"""Synthetic transaction data generator.

Creates realistic-looking payment transactions with a small fraud fraction.
Fraud is not random: fraudulent rows are drawn from riskier patterns
(high amounts, foreign countries, night hours, new devices), so a model
trained on this data learns signal instead of noise.

All data is synthetic. No real customer data is used anywhere in this project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COUNTRIES = ["US", "US", "US", "US", "CA", "GB", "IN", "MX", "BR", "NG", "RU"]
MERCHANT_CATEGORIES = ["grocery", "fuel", "online_retail", "travel", "electronics",
                       "restaurant", "atm", "subscription"]
CHANNELS = ["card_present", "online", "mobile_wallet"]


def generate_transactions(n: int = 10_000, fraud_rate: float = 0.02,
                          seed: int = 42) -> pd.DataFrame:
    """Generate n synthetic transactions; ~fraud_rate of them are fraud."""
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate

    amount = np.where(
        is_fraud,
        rng.lognormal(mean=5.2, sigma=0.9, size=n),      # fraud skews larger
        rng.lognormal(mean=3.6, sigma=0.8, size=n),
    ).round(2)

    hour = np.where(
        is_fraud,
        rng.integers(0, 5, size=n),                       # fraud skews to night hours
        rng.integers(6, 24, size=n),
    )

    country = np.where(
        is_fraud,
        rng.choice(COUNTRIES, size=n, p=[.30, .30, .05, .05, .05, .05, .05, .05, .05, .03, .02]),
        rng.choice(COUNTRIES, size=n, p=[.55, .25, .05, .04, .03, .03, .02, .02, .005, .003, .002]),
    )

    df = pd.DataFrame({
        "transaction_id": [f"txn_{i:07d}" for i in range(n)],
        "account_id": rng.integers(1, 2000, size=n),
        "amount": amount,
        "hour": hour,
        "country": country,
        "merchant_category": rng.choice(MERCHANT_CATEGORIES, size=n),
        "channel": rng.choice(CHANNELS, size=n, p=[0.5, 0.35, 0.15]),
        "device_age_days": np.where(is_fraud,
                                    rng.integers(0, 10, size=n),      # new devices are riskier
                                    rng.integers(30, 1500, size=n)),
        "txn_count_24h": np.where(is_fraud,
                                  rng.integers(8, 30, size=n),        # bursts are riskier
                                  rng.integers(0, 8, size=n)),
        "is_fraud": is_fraud.astype(int),
    })
    return df


if __name__ == "__main__":
    data = generate_transactions()
    out = "data/transactions.csv"
    data.to_csv(out, index=False)
    print(f"wrote {out}: {len(data)} rows, fraud rate {data.is_fraud.mean():.3f}")
