import joblib
import pandas as pd

from fraud_serving.data_generator import generate_transactions
from fraud_serving.features import FEATURE_COLUMNS, build_features
from fraud_serving.train import MODEL_FILENAME, train_and_evaluate


def test_training_saves_a_working_model(tmp_path):
    metrics = train_and_evaluate(
        n=2000,
        seed=7,
        artifact_dir=tmp_path,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )

    # Metrics are reported and the model actually learned the fraud signal.
    assert metrics["n_train"] + metrics["n_test"] == 2000
    assert metrics["roc_auc"] > 0.70

    # The saved artifact loads and scores new transactions end to end:
    # raw transaction -> shared build_features() -> model probability.
    model_path = tmp_path / MODEL_FILENAME
    assert model_path.exists()
    assert (tmp_path / "metrics.json").exists()

    model = joblib.load(model_path)
    sample = generate_transactions(n=50, seed=99)
    probabilities = model.predict_proba(build_features(sample))[:, 1]
    assert len(probabilities) == 50
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    # Feature order the model expects matches the shared pipeline exactly.
    assert list(build_features(sample).columns) == FEATURE_COLUMNS
    assert isinstance(build_features(sample), pd.DataFrame)
