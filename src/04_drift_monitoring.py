"""Milestone 4: compare a scored batch with the T0 reference and publish the result.

Evidently measures PSI and missing values, ``judge_drift`` applies the alert rules, and the
result goes to Pushgateway (alerts), Postgres ``drift_runs`` (audit) and an HTML report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
import psycopg2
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
from src.common.drift import (
    MONITORED_COLUMNS,
    PREDICTION_COL,
    DriftMeasurement,
    DriftRun,
    DriftVerdict,
    judge_drift,
    measure_drift,
)


def publish_prometheus(
    m: DriftMeasurement, verdict: DriftVerdict, batch_name: str, settings: Settings
) -> None:
    """Publish monitoring metrics to Pushgateway."""

    registry = CollectorRegistry()

    drift_gauge = Gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "Dataset drift detected",
        registry=registry,
    )

    drift_gauge.set(int(verdict.dataset_drift_detected))

    share_gauge = Gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of drifted features",
        registry=registry,
    )

    share_gauge.set(m.drifted_features_share)

    prediction_gauge = Gauge(
        METRIC_PREDICTION_DRIFT_SCORE,
        "Prediction drift PSI",
        registry=registry,
    )

    prediction_gauge.set(m.prediction_psi)

    psi_gauge = Gauge(
        METRIC_DATA_DRIFT_PSI,
        "PSI per input feature",
        ["feature"],
        registry=registry,
    )

    for feature, value in m.feature_psi.items():
        psi_gauge.labels(feature=feature).set(value)

    missing_gauge = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Missing value ratio per feature",
        ["feature"],
        registry=registry,
    )

    for feature, value in m.missing_ratios.items():
        missing_gauge.labels(feature=feature).set(value)

    probability_gauge = Gauge(
        METRIC_MEAN_PREDICTED_PROB,
        "Mean predicted churn probability",
        registry=registry,
    )

    probability_gauge.set(m.mean_predicted_prob)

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


def save_to_postgres(drift_run: DriftRun, settings: Settings) -> None:
    """Insert the audit row into mlops_monitoring.drift_runs."""
    sql, values = drift_run.insert_statement()
    connection = psycopg2.connect(settings.monitoring_postgres_dsn)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, values)
    finally:
        connection.close()

    print("Monitoring run saved to PostgreSQL.")


def check_scored_by_champion(name: str, frame: pd.DataFrame, champion_run_id: str) -> None:
    """Prediction PSI is only valid when both frames were scored by the current champion."""
    run_ids = set(frame["model_run_id"])
    if run_ids != {champion_run_id}:
        raise ValueError(
            f"{name} was scored by model run {run_ids}, but @champion is run "
            f"{champion_run_id}. Run `make infer` and `make monitor` again."
        )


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

    required_columns = MONITORED_COLUMNS + [PREDICTION_COL, "model_run_id"]

    for name, frame in [
        ("reference", reference),
        ("current", current),
    ]:
        missing = set(required_columns) - set(frame.columns)

        if missing:
            raise ValueError(f"{name} dataset missing columns: {missing}")

        if frame.empty:
            raise ValueError(f"{name} dataset is empty.")

        check_scored_by_champion(name, frame, champion.run_id)

    print("Reference rows:", len(reference))
    print("Current rows:", len(current))

    # Measure (Evidently) and decide (pure rules)
    measurement = measure_drift(reference, current, html_report_path)
    verdict = judge_drift(measurement)

    # Export metrics and audit row
    publish_prometheus(measurement, verdict, batch_name, settings)
    save_to_postgres(
        DriftRun.of(
            batch_name,
            settings.mlflow_model_name,
            champion.version,
            measurement,
            verdict,
            html_report_path,
        ),
        settings,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("MONITORING SUMMARY")
    print("=" * 60)
    print("Batch:", batch_name)
    print("Status:", "DRIFT ALERT" if verdict.dataset_drift_detected else "STABLE")
    print("Data quality:", "ALERT" if verdict.data_quality_alert else "OK")
    for reason in verdict.reasons:
        print("  -", reason)
    print("Drifted features share:", f"{measurement.drifted_features_share:.2%}")
    print("Maximum feature PSI:", f"{measurement.max_feature_psi:.4f}")
    print("Prediction drift PSI:", f"{measurement.prediction_psi:.4f}")
    print("Daily hours PSI:", f"{measurement.feature_psi['daily_hours']:.4f}")
    print("Mean daily hours:", f"{measurement.daily_hours_mean:.4f}")
    print("Missing eNPS ratio:", f"{measurement.missing_ratios['enps_score']:.2%}")
    print("Mean predicted churn probability:", f"{measurement.mean_predicted_prob:.4f}")

    print("\nFEATURE PSI VALUES")

    for feature, psi in sorted(
        measurement.feature_psi.items(),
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
