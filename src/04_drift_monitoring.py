from __future__ import annotations

import argparse
import math
from pathlib import Path

import mlflow
import pandas as pd
import psycopg2
from evidently import Report
from evidently.metrics import MissingValueCount, ValueDrift
from evidently.presets import DataDriftPreset
from mlflow import MlflowClient
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

FEATURE_COLUMNS = [
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]

FEATURE_PSI_THRESHOLD = 0.1
DATASET_DRIFT_THRESHOLD = 0.3
PREDICTION_DRIFT_THRESHOLD = 0.2
CRITICAL_HOURS_PSI = 1.0


def calculate_drift(reference, current, report_path):
    """Calculate PSI and save Evidently HTML report."""

    columns = FEATURE_COLUMNS + ["prediction_proba"]

    reference_data = reference[columns].copy()
    current_data = current[columns].copy()

    report = Report(
        [
            DataDriftPreset(
                columns=FEATURE_COLUMNS,
                method="psi",
                threshold=FEATURE_PSI_THRESHOLD,
                drift_share=DATASET_DRIFT_THRESHOLD,
            ),
            ValueDrift(
                column="prediction_proba",
                method="psi",
                threshold=PREDICTION_DRIFT_THRESHOLD,
            ),
            MissingValueCount(
                column="enps_score",
            ),
        ],
        include_tests=True,
    )

    print("Running Evidently analysis...", flush=True)

    snapshot = report.run(
        reference_data=reference_data,
        current_data=current_data,
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    snapshot.save_html(str(report_path))

    print("HTML report saved:", report_path)

    result = snapshot.dict()

    feature_psi = {}
    drift_share = None

    for metric in result["metrics"]:
        name = metric.get("metric_name", "")
        config = metric.get("config", {})
        value = metric.get("value")

        if "DriftedColumnsCount" in name:
            drift_share = float(value["share"])

        elif "ValueDrift" in name:
            column = config.get("column")

            if column is not None:
                feature_psi[column] = float(value)

    missing = set(columns) - set(feature_psi)

    if missing:
        raise RuntimeError(f"Missing Evidently PSI metrics: {missing}")

    if drift_share is None:
        raise RuntimeError("Evidently dataset drift share not found.")

    if not all(math.isfinite(value) for value in feature_psi.values()):
        raise RuntimeError("Invalid PSI values.")

    prediction_psi = feature_psi.pop("prediction_proba")

    max_feature_psi = max(feature_psi.values())

    # Dataset drift or prediction drift.
    # Also alert on severe drift of critical daily_hours.
    drift_detected = bool(
        drift_share >= DATASET_DRIFT_THRESHOLD
        or prediction_psi >= PREDICTION_DRIFT_THRESHOLD
        or feature_psi["daily_hours"] >= CRITICAL_HOURS_PSI
    )

    missing_ratios = {column: float(current[column].isna().mean()) for column in columns}

    return {
        "dataset_drift_detected": drift_detected,
        "drifted_features_share": drift_share,
        "max_feature_psi": max_feature_psi,
        "prediction_drift_score": prediction_psi,
        "enps_missing_ratio": missing_ratios["enps_score"],
        "daily_hours_mean": float(current["daily_hours"].mean()),
        "mean_predicted_prob": float(current["prediction_proba"].mean()),
        "feature_psi": feature_psi,
        "missing_ratios": missing_ratios,
    }


def publish_prometheus(metrics, batch_name, settings):
    """Publish monitoring metrics to Pushgateway."""

    registry = CollectorRegistry()

    drift_gauge = Gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "Dataset drift detected",
        registry=registry,
    )

    drift_gauge.set(int(metrics["dataset_drift_detected"]))

    share_gauge = Gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of drifted features",
        registry=registry,
    )

    share_gauge.set(metrics["drifted_features_share"])

    prediction_gauge = Gauge(
        METRIC_PREDICTION_DRIFT_SCORE,
        "Prediction drift PSI",
        registry=registry,
    )

    prediction_gauge.set(metrics["prediction_drift_score"])

    psi_gauge = Gauge(
        METRIC_DATA_DRIFT_PSI,
        "PSI per input feature",
        ["feature"],
        registry=registry,
    )

    for feature, value in metrics["feature_psi"].items():
        psi_gauge.labels(feature=feature).set(value)

    missing_gauge = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Missing value ratio per feature",
        ["feature"],
        registry=registry,
    )

    for feature, value in metrics["missing_ratios"].items():
        missing_gauge.labels(feature=feature).set(value)

    probability_gauge = Gauge(
        METRIC_MEAN_PREDICTED_PROB,
        "Mean predicted churn probability",
        registry=registry,
    )

    probability_gauge.set(metrics["mean_predicted_prob"])

    push_to_gateway(
        settings.pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        grouping_key={
            "batch": batch_name,
        },
        registry=registry,
        timeout=30,
    )

    print("Prometheus metrics published successfully.")


def save_to_postgres(
    metrics,
    batch_name,
    model_name,
    model_version,
    report_path,
    settings,
):
    """Save monitoring run to PostgreSQL."""

    sql = """
        INSERT INTO drift_runs (
            batch_name,
            model_name,
            model_version,
            dataset_drift_detected,
            drifted_features_share,
            max_feature_psi,
            prediction_drift_score,
            enps_missing_ratio,
            daily_hours_mean,
            mean_predicted_prob,
            report_path
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s
        )
    """

    values = (
        batch_name,
        model_name,
        str(model_version),
        metrics["dataset_drift_detected"],
        metrics["drifted_features_share"],
        metrics["max_feature_psi"],
        metrics["prediction_drift_score"],
        metrics["enps_missing_ratio"],
        metrics["daily_hours_mean"],
        metrics["mean_predicted_prob"],
        str(report_path),
    )

    connection = psycopg2.connect(settings.monitoring_postgres_dsn)

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, values)
    finally:
        connection.close()

    print("Monitoring run saved to PostgreSQL.")


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> None:
    """Run drift monitoring for a production batch."""

    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        settings.mlflow_model_name,
        settings.mlflow_champion_alias,
    )

    if html_report_path is None:
        html_report_path = settings.reports_dir / f"drift_{batch_name}.html"

    print("=" * 60)
    print("DRIFT MONITORING")
    print("=" * 60)
    print("Batch:", batch_name)
    print("Reference:", reference_path)
    print("Current:", current_path)
    print("Champion version:", champion.version)

    # Load scored datasets
    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)

    required_columns = FEATURE_COLUMNS + ["prediction_proba"]

    for name, frame in [
        ("reference", reference),
        ("current", current),
    ]:
        missing = set(required_columns) - set(frame.columns)

        if missing:
            raise ValueError(f"{name} dataset missing columns: {missing}")

        if frame.empty:
            raise ValueError(f"{name} dataset is empty.")

    print("Reference rows:", len(reference))
    print("Current rows:", len(current))

    # Calculate monitoring metrics
    metrics = calculate_drift(
        reference,
        current,
        html_report_path,
    )

    # Export metrics
    publish_prometheus(
        metrics,
        batch_name,
        settings,
    )

    # Save audit history
    save_to_postgres(
        metrics,
        batch_name,
        settings.mlflow_model_name,
        champion.version,
        html_report_path,
        settings,
    )

    # Print summary
    status = "DRIFT ALERT" if metrics["dataset_drift_detected"] else "STABLE"

    print("\n" + "=" * 60)
    print("MONITORING SUMMARY")
    print("=" * 60)

    print("Batch:", batch_name)
    print("Status:", status)

    print(
        "Drifted features share:",
        f"{metrics['drifted_features_share']:.2%}",
    )

    print(
        "Maximum feature PSI:",
        f"{metrics['max_feature_psi']:.4f}",
    )

    print(
        "Prediction drift PSI:",
        f"{metrics['prediction_drift_score']:.4f}",
    )

    print(
        "Daily hours PSI:",
        f"{metrics['feature_psi']['daily_hours']:.4f}",
    )

    print(
        "Mean daily hours:",
        f"{metrics['daily_hours_mean']:.4f}",
    )

    print(
        "Missing eNPS ratio:",
        f"{metrics['enps_missing_ratio']:.2%}",
    )

    print(
        "Mean predicted churn probability:",
        f"{metrics['mean_predicted_prob']:.4f}",
    )

    print("\nFEATURE PSI VALUES")

    for feature, psi in sorted(
        metrics["feature_psi"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"{feature:30s}: {psi:.4f}")

    print("\nReport:", html_report_path)
    print("Drift monitoring completed successfully.")


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Monitor employee churn drift.")

    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--current",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-name",
        required=True,
    )

    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
