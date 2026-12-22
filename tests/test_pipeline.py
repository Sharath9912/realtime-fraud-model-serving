import pandas as pd

from fraud_serving.data_generator import generate_transactions
from fraud_serving.features import FEATURE_COLUMNS, build_features


def test_generator_shape_and_labels():
    df = generate_transactions(n=1000, seed=1)
    assert len(df) == 1000
    assert set(df["is_fraud"].unique()) <= {0, 1}
    assert 0 < df["is_fraud"].mean() < 0.10  # small fraud fraction


def test_generator_is_deterministic():
    a = generate_transactions(n=100, seed=7)
    b = generate_transactions(n=100, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_features_columns_and_flags():
    df = generate_transactions(n=200, seed=3)
    feats = build_features(df)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats["is_night"].isin([0, 1]).all()
    assert (feats.loc[df["hour"] < 6, "is_night"] == 1).all()
    assert (feats["amount_x_velocity"] == feats["amount"] * feats["txn_count_24h"]).all()
