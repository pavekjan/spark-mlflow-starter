"""Drift monitoring: Evidently measurement (adapter) and the drift verdict (pure rules).

``measure_drift`` runs Evidently on a scored Batch against the T0 reference and returns plain
numbers (a ``DriftMeasurement``). ``judge_drift`` turns those numbers into a ``DriftVerdict``
without any I/O, so every alert rule is testable with plain numbers. ``DriftRun`` is the audit
row stored in ``mlops_monitoring.drift_runs``.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.metrics import MissingValueCount, ValueDrift
from evidently.presets import DataDriftPreset

# Raw input columns compared with PSI against the T0 reference.
MONITORED_COLUMNS: list[str] = [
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
PREDICTION_COL = "prediction_proba"

# A column drifts at PSI >= FEATURE_PSI_THRESHOLD.
FEATURE_PSI_THRESHOLD = 0.1
# Dataset drift: drifted share, prediction PSI or daily_hours PSI at or above its threshold.
DATASET_DRIFT_THRESHOLD = 0.3
PREDICTION_DRIFT_THRESHOLD = 0.2
CRITICAL_HOURS_PSI = 1.0
# Data quality alert: enps_score missing ratio strictly above this value.
# Must match the "Upstream eNPS Missing Values Spike" rule in drift_alerts.yml (tested).
ENPS_MISSING_THRESHOLD = 0.05


@dataclass(frozen=True)
class DriftMeasurement:
    """What Evidently measured for one Batch against the reference."""

    feature_psi: dict[str, float]  # PSI per monitored column
    drifted_features_share: float
    prediction_psi: float
    missing_ratios: dict[str, float]  # per monitored column and prediction_proba
    daily_hours_mean: float
    mean_predicted_prob: float

    @property
    def max_feature_psi(self) -> float:
        return max(self.feature_psi.values())


@dataclass(frozen=True)
class DriftVerdict:
    """Decision for one Batch, with the rules that fired in plain words."""

    dataset_drift_detected: bool
    data_quality_alert: bool
    reasons: list[str]


def judge_drift(m: DriftMeasurement) -> DriftVerdict:
    """Apply the alert rules to a measurement. Pure: no I/O, no Evidently."""
    drift_reasons = []
    if m.drifted_features_share >= DATASET_DRIFT_THRESHOLD:
        drift_reasons.append(
            f"drifted feature share {m.drifted_features_share:.3f} >= {DATASET_DRIFT_THRESHOLD}"
        )
    if m.prediction_psi >= PREDICTION_DRIFT_THRESHOLD:
        drift_reasons.append(
            f"prediction PSI {m.prediction_psi:.4f} >= {PREDICTION_DRIFT_THRESHOLD}"
        )
    hours_psi = m.feature_psi["daily_hours"]
    if hours_psi >= CRITICAL_HOURS_PSI:
        drift_reasons.append(f"daily_hours PSI {hours_psi:.4f} >= {CRITICAL_HOURS_PSI}")

    enps_missing = m.missing_ratios["enps_score"]
    dq_alert = enps_missing > ENPS_MISSING_THRESHOLD
    dq_reasons = [f"enps_score missing {enps_missing:.1%} > {ENPS_MISSING_THRESHOLD:.0%}"]

    return DriftVerdict(
        dataset_drift_detected=bool(drift_reasons),
        data_quality_alert=dq_alert,
        reasons=drift_reasons + (dq_reasons if dq_alert else []),
    )


def measure_drift(
    reference: pd.DataFrame, current: pd.DataFrame, report_path: Path
) -> DriftMeasurement:
    """Run Evidently (PSI, missing values), save the HTML report and return plain numbers."""
    columns = MONITORED_COLUMNS + [PREDICTION_COL]
    report = Report(
        [
            DataDriftPreset(
                columns=MONITORED_COLUMNS,
                method="psi",
                threshold=FEATURE_PSI_THRESHOLD,
                drift_share=DATASET_DRIFT_THRESHOLD,
            ),
            ValueDrift(column=PREDICTION_COL, method="psi", threshold=PREDICTION_DRIFT_THRESHOLD),
            MissingValueCount(column="enps_score"),
        ],
        include_tests=True,
    )
    print("Running Evidently analysis...", flush=True)
    snapshot = report.run(reference_data=reference[columns], current_data=current[columns])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))
    print("HTML report saved:", report_path)

    psi: dict[str, float] = {}
    drift_share = None
    for metric in snapshot.dict()["metrics"]:
        name = metric.get("metric_name", "")
        value = metric.get("value")
        if "DriftedColumnsCount" in name:
            drift_share = float(value["share"])
        elif "ValueDrift" in name and metric.get("config", {}).get("column") is not None:
            psi[metric["config"]["column"]] = float(value)

    missing = set(columns) - set(psi)
    if missing:
        raise RuntimeError(f"Missing Evidently PSI metrics: {missing}")
    if drift_share is None:
        raise RuntimeError("Evidently dataset drift share not found.")
    if not all(math.isfinite(v) for v in psi.values()):
        raise RuntimeError("Invalid PSI values.")

    prediction_psi = psi.pop(PREDICTION_COL)
    return DriftMeasurement(
        feature_psi=psi,
        drifted_features_share=drift_share,
        prediction_psi=prediction_psi,
        missing_ratios={c: float(current[c].isna().mean()) for c in columns},
        daily_hours_mean=float(current["daily_hours"].mean()),
        mean_predicted_prob=float(current[PREDICTION_COL].mean()),
    )


@dataclass(frozen=True)
class DriftRun:
    """One audit row of ``drift_runs``; field names are the table's column names (tested)."""

    batch_name: str
    model_name: str
    model_version: str
    dataset_drift_detected: bool
    drifted_features_share: float
    max_feature_psi: float
    prediction_drift_score: float
    enps_missing_ratio: float
    daily_hours_mean: float
    mean_predicted_prob: float
    report_path: str

    @classmethod
    def of(
        cls,
        batch_name: str,
        model_name: str,
        model_version: str,
        m: DriftMeasurement,
        verdict: DriftVerdict,
        report_path: Path,
    ) -> DriftRun:
        return cls(
            batch_name=batch_name,
            model_name=model_name,
            model_version=str(model_version),
            dataset_drift_detected=verdict.dataset_drift_detected,
            drifted_features_share=m.drifted_features_share,
            max_feature_psi=m.max_feature_psi,
            prediction_drift_score=m.prediction_psi,
            enps_missing_ratio=m.missing_ratios["enps_score"],
            daily_hours_mean=m.daily_hours_mean,
            mean_predicted_prob=m.mean_predicted_prob,
            report_path=str(report_path),
        )

    def insert_statement(self) -> tuple[str, tuple]:
        """Parameterised INSERT for psycopg2, built from the dataclass fields."""
        columns = [f.name for f in fields(self)]
        sql = (
            f"INSERT INTO drift_runs ({', '.join(columns)}) "
            f"VALUES ({', '.join(['%s'] * len(columns))})"
        )
        return sql, astuple(self)
