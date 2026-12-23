"""Model training with MLflow experiment tracking.

Trains a fraud-scoring classifier on synthetic transactions, using the
exact same shared feature pipeline (build_features) that the serving API
will use later — so training and serving can never drift apart.

What happens in one run:
  1. Generate synthetic transactions (or reuse the generator's defaults).
  2. Build features with build_features() and split train/test (stratified).
  3. Train a HistGradientBoostingClassifier — a fast gradient-boosting
     model from scikit-learn that handles non-linear fraud patterns well.
  4. Score the held-out test set (ROC-AUC, average precision, accuracy).
  5. Log params + metrics to MLflow and save the model to artifacts/.

All data is synthetic. No real customer data is used anywhere in this project.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from fraud_serving.data_generator import generate_transactions
from fraud_serving.features import FEATURE_COLUMNS, build_features

DEFAULT_ARTIFACT_DIR = Path("artifacts")
MODEL_FILENAME = "model.joblib"
METRICS_FILENAME = "metrics.json"
EXPERIMENT_NAME = "fraud-model-serving"


def train_and_evaluate(
    n: int = 10_000,
    seed: int = 42,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    tracking_uri: str | None = None,
    log_to_mlflow: bool = True,
) -> dict:
    """Train the fraud model, log the run, save the artifact, return metrics."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    df = generate_transactions(n=n, seed=seed)
    features = build_features(df)
    labels = df["is_fraud"]

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=seed, stratify=labels
    )

    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=seed,
    )
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "fraud_rate": float(labels.mean()),
    }
    params = {
        "model_type": "HistGradientBoostingClassifier",
        "max_iter": model.max_iter,
        "learning_rate": model.learning_rate,
        "max_leaf_nodes": model.max_leaf_nodes,
        "n_rows": n,
        "seed": seed,
        "features": ",".join(FEATURE_COLUMNS),
    }

    model_path = artifact_dir / MODEL_FILENAME
    joblib.dump(model, model_path)
    (artifact_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2))

    if log_to_mlflow:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(model_path))

    return metrics


def main() -> None:
    metrics = train_and_evaluate()
    print("Training complete. Held-out test metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"Model saved to {DEFAULT_ARTIFACT_DIR / MODEL_FILENAME}")


if __name__ == "__main__":
    main()
