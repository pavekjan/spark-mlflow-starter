"""Shared, leak-free feature engineering used by training (M1/M2) and batch inference (M3).

Keeping the rolling-window logic in ONE place guarantees that offline training features
and production inference features are computed identically (no training/serving skew).
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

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


def compute_rolling_features(raw_df: DataFrame) -> DataFrame:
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


def select_feature_table(features_df: DataFrame) -> DataFrame:
    """Project the Feast offline table: entity key, timestamps and feature columns."""
    feature_cols = [
        F.col(c).cast("double").alias(c) if c in NUMERIC_PROFILE_FEATURES else F.col(c)
        for c in FEATURE_COLUMNS
    ]
    return features_df.withColumn(CREATED_TIMESTAMP_COL, F.current_timestamp()).select(
        ENTITY_KEY, TIMESTAMP_COL, CREATED_TIMESTAMP_COL, *feature_cols
    )
