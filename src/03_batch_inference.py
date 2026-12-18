from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.feature_engineering import (
    ENTITY_KEY,
    TIMESTAMP_COL,
    compute_rolling_features,
    select_feature_table,
)
from src.common.spark_session import get_spark_session

# Raw columns drift monitoring reads from the scored file. select_feature_table
# keeps the Feast view and drops these.
MONITORED_RAW_EXTRAS = ("hourly_rate_eur", "is_weekend_work", "billable_ratio")


def build_features(input_path: Path) -> pd.DataFrame:
    """Compute rolling features for one incoming batch.

    Windows come from ``compute_rolling_features`` (the same function as training).
    The window sees only rows in this file; earlier history is not prepended.
    """

    spark = get_spark_session("Employee Churn Inference")

    try:
        raw_df = spark.read.parquet(str(input_path))
        with_rolling = compute_rolling_features(raw_df)
        projected = select_feature_table(with_rolling)
        extras = with_rolling.select(ENTITY_KEY, TIMESTAMP_COL, *MONITORED_RAW_EXTRAS)
        features_sdf = projected.join(extras, on=[ENTITY_KEY, TIMESTAMP_COL], how="left")
        return features_sdf.toPandas()

    finally:
        spark.stop()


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

    df["event_timestamp"] = pd.to_datetime(
        df["event_timestamp"],
        utc=True,
    )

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

    # 7. Validate predictions
    assert len(predictions) == len(df)

    assert df["prediction"].isin([0, 1]).all()

    assert np.isfinite(df["prediction_proba"]).all()

    assert df["prediction_proba"].between(0.0, 1.0).all()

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
