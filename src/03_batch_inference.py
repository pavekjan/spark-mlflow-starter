"""Milestone 3: score one production batch with the model behind ``@champion``.

Knows only the Registry URI. The model signature says which features to pass, and the decision
threshold is part of the registered model. Nothing is imported from the training script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from src.common.config import Settings
from src.common.feature_engineering import build_features

# Must match ENPS_MISSING_THRESHOLD in src/common/drift.py (tested).
MISSING_SHARE_THRESHOLD = 0.05


def find_missing_shares(features: pd.DataFrame) -> dict[str, float]:
    """Return the features whose share of missing values is above the threshold."""
    shares = features.isna().mean()
    return shares[shares > MISSING_SHARE_THRESHOLD].to_dict()
    

def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a batch using the MLflow production model."""

    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    print("=" * 60)
    print("BATCH INFERENCE")
    print("=" * 60)
    print("Batch:", batch_name)
    print("Input:", input_path)
    print("Model URI:", model_uri)

    # 1. Build inference features
    print("\nBuilding features...", flush=True)

    df = build_features(input_path)

    print("Input rows:", len(df))

    if df.empty:
        raise ValueError("Input batch is empty.")

    if df.duplicated(["emp_id", "event_timestamp"]).any():
        raise ValueError("Duplicate employee timestamps.")

    # 2. Load model signature from MLflow
    print("\nLoading model signature...")

    model_info = mlflow.models.get_model_info(model_uri)

    if model_info.signature is None:
        raise ValueError("Model signature is missing.")

    feature_names = model_info.signature.inputs.input_names()

    print("Expected features:", feature_names)

    missing_features = [name for name in feature_names if name not in df.columns]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    # 3. Prepare model input
    X = df[feature_names].copy()

    # Warn only: the model fills the gaps itself, so the batch is still scored
    for name, share in find_missing_shares(X).items():
        print(f"WARNING: {name} has {share:.1%} missing values")
        
    # Match numerical types used during training
    for name in feature_names:
        if pd.api.types.is_numeric_dtype(X[name]):
            X[name] = X[name].astype("float64")

    # 4. Load production champion
    print("\nLoading champion model...", flush=True)

    model = mlflow.sklearn.load_model(model_uri)

    # 5. Generate predictions
    print("Generating predictions...", flush=True)

    predictions = model.predict(X)

    positive_class_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X)[:, positive_class_index]

    df["prediction"] = predictions.astype("int32")

    df["prediction_proba"] = probabilities.astype("float64")

    # 6. Add batch metadata
    df["batch_name"] = batch_name
    df["model_uri"] = model_uri
    # The alias can move later; the run id says which model really scored these rows.
    df["model_run_id"] = model_info.run_id

    # 7. Validate predictions
    if not df["prediction"].isin([0, 1]).all():
        raise ValueError("Predictions must be 0 or 1.")

    if not df["prediction_proba"].between(0.0, 1.0).all():  # also False for NaN
        raise ValueError("Prediction probabilities must be in [0, 1].")

    # 8. Display batch summary
    print("\nBATCH SUMMARY")
    print("-" * 60)

    print("Batch:", batch_name)
    print("Total rows:", len(df))

    print(
        "Employees:",
        df["emp_id"].nunique(),
    )

    print(
        "Predicted churn:",
        int(df["prediction"].sum()),
    )

    print(
        "Predicted churn rate:",
        f"{df['prediction'].mean():.2%}",
    )

    print(
        "Mean churn probability:",
        f"{df['prediction_proba'].mean():.4f}",
    )

    print(
        "Mean daily hours:",
        f"{df['daily_hours'].mean():.4f}",
    )

    print(
        "Missing eNPS values:",
        int(df["enps_score"].isna().sum()),
    )

    print(
        "Missing eNPS ratio:",
        f"{df['enps_score'].isna().mean():.2%}",
    )

    # 9. Save scored data
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        output_path,
        index=False,
    )

    print("\nOutput:", output_path)
    print("Saved rows:", len(df))

    print("Batch inference completed successfully.")


def parse_args() -> argparse.Namespace:

    settings = Settings.from_env()

    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"

    parser = argparse.ArgumentParser(description="Run batch inference via MLflow champion.")

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-name",
        required=True,
    )

    parser.add_argument(
        "--model-uri",
        default=default_uri,
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
