"""Feature pipeline: raw daily snapshots -> model features.

``build_features`` is the one entry point used by training (``01_build_features``) and
batch inference (``03_batch_inference``), so both compute the rolling windows with the
same code (no training/serving skew in the feature logic).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.common.spark_session import get_spark_session

ENTITY_KEY = "emp_id"
TIMESTAMP_COL = "event_timestamp"
CREATED_TIMESTAMP_COL = "created_timestamp"
TARGET_COL = "churned_within_30d"

OVERTIME_THRESHOLD_HOURS = 9.0

# Rolling behavioural features engineered in PySpark (Milestone 1).
ROLLING_FEATURES: list[str] = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

# Profile & survey attributes passed through from the raw daily snapshot.
CATEGORICAL_FEATURES: list[str] = ["department", "seniority_level", "work_mode"]
NUMERIC_PROFILE_FEATURES: list[str] = [
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]

# Full feature list exposed by the Feast FeatureView (order matters for consistency).
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_PROFILE_FEATURES + ROLLING_FEATURES

# Columns of the Feast offline feature table.
FEATURE_TABLE_COLUMNS: list[str] = [
    ENTITY_KEY,
    TIMESTAMP_COL,
    CREATED_TIMESTAMP_COL,
    *FEATURE_COLUMNS,
]


def build_features(batch: Path | str) -> pd.DataFrame:
    """Return the batch rows with all raw columns plus the rolling model features.

    ``batch`` is a Parquet path with one row per employee per day. The windows only see
    rows of this batch, so the first days of a short batch get partial windows.

    The result has exactly the batch rows, sorted by ``emp_id, event_timestamp``, with
    UTC-aware timestamps, numeric profile features as float64, rolling counts as int64 and
    a ``created_timestamp`` column. ``FEATURE_TABLE_COLUMNS`` selects the Feast table.
    """
    spark = get_spark_session("feature_pipeline")
    raw_sdf = spark.read.parquet(str(batch))

    features_sdf = _compute_rolling_features(raw_sdf).withColumn(
        CREATED_TIMESTAMP_COL, F.current_timestamp()
    )
    for col in NUMERIC_PROFILE_FEATURES:
        features_sdf = features_sdf.withColumn(col, F.col(col).cast("double"))

    # Hand over to pandas via a temporary Parquet file: independent of Spark<->Arrow JVM
    # quirks (toPandas() with Arrow breaks on some Java versions).
    with tempfile.TemporaryDirectory(prefix="features_") as tmp_dir:
        features_sdf.coalesce(1).write.mode("overwrite").parquet(tmp_dir + "/out")
        features_pdf = pd.read_parquet(tmp_dir + "/out")
    features_pdf = features_pdf.sort_values([ENTITY_KEY, TIMESTAMP_COL], ignore_index=True)

    # Spark returns naive timestamps in the session time zone (UTC) -> make them tz-aware.
    for col in (TIMESTAMP_COL, CREATED_TIMESTAMP_COL):
        ts = pd.to_datetime(features_pdf[col])
        ts = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
        features_pdf[col] = ts

    return features_pdf


def _compute_rolling_features(raw_df: DataFrame) -> DataFrame:
    """Add leak-free 7-day / 30-day rolling features per employee.

    Each window is ordered by ``event_timestamp`` and bounded by ``rowsBetween(-N, 0)``:
    it only looks at the current day and the N preceding daily snapshots, never at
    future rows, so no information from after ``event_timestamp`` can leak into a feature.
    The raw data holds exactly one row per employee per calendar day (weekends filled
    with 0 h), so 7 rows == 7 days and 30 rows == 30 days.
    """
    by_emp = Window.partitionBy(ENTITY_KEY).orderBy(TIMESTAMP_COL)
    last_7d = by_emp.rowsBetween(-6, Window.currentRow)
    last_30d = by_emp.rowsBetween(-29, Window.currentRow)

    is_overtime = (F.col("daily_hours") > OVERTIME_THRESHOLD_HOURS).cast("long")

    return (
        raw_df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(last_7d))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(last_30d))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(last_7d).cast("long"))
        .withColumn(
            "weekend_work_days_30d",
            F.sum(F.col("is_weekend_work").cast("long")).over(last_30d).cast("long"),
        )
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(last_30d))
    )
