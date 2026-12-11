"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

- Entity ``employee`` keyed by ``emp_id``.
- ``FileSource`` reading the PySpark-built offline table from MinIO (S3-compatible).
- ``FeatureView`` ``employee_churn_features`` exposing rolling behavioural features plus
  profile & survey attributes, materialized into the Redis online store.

Apply with ``feast -c feature_repo apply`` (or ``make build-features``, which applies,
materializes and verifies point-in-time joins automatically).
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = os.getenv(
    "FEAST_OFFLINE_FEATURES_URI",
    "s3://feast-offline/features/employee_churn_features.parquet",
)
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

employee = Entity(
    name="employee",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee (one row per employee per daily snapshot).",
)

employee_features_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    # The endpoint override only applies to S3 paths (local paths are used in unit tests).
    s3_endpoint_override=S3_ENDPOINT_URL if OFFLINE_FEATURES_URI.startswith("s3://") else None,
)

employee_churn_features = FeatureView(
    name="employee_churn_features",
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    online=True,
    source=employee_features_source,
    schema=[
        # Profile attributes (categorical)
        Field(name="department", dtype=String),
        Field(name="seniority_level", dtype=String),
        Field(name="work_mode", dtype=String),
        # Profile & survey attributes (numeric)
        Field(name="compa_ratio", dtype=Float64),
        Field(name="tenure_years", dtype=Float64),
        Field(name="months_since_promotion", dtype=Float64),
        Field(name="distance_km", dtype=Float64),
        Field(name="daily_hours", dtype=Float64),
        Field(name="enps_score", dtype=Float64),
        Field(name="work_life_balance", dtype=Float64),
        Field(name="compensation_fairness", dtype=Float64),
        Field(name="manager_support", dtype=Float64),
        Field(name="career_growth", dtype=Float64),
        # Rolling behavioural features (PySpark Window, leak-free)
        Field(name="avg_daily_hours_7d", dtype=Float64),
        Field(name="avg_daily_hours_30d", dtype=Float64),
        Field(name="overtime_days_7d", dtype=Int64),
        Field(name="weekend_work_days_30d", dtype=Int64),
        Field(name="avg_billable_ratio_30d", dtype=Float64),
    ],
    tags={"team": "people-analytics", "milestone": "1"},
)
