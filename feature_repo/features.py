
from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = (
    "s3://feast-offline/features/employee_churn_features.parquet"
)

S3_ENDPOINT_URL = os.getenv(
    "FEAST_S3_ENDPOINT_URL",
    "http://minio:9000",
)

DEFAULT_FEATURE_TTL = timedelta(days=365)


# Employee identifier
emp_id = Entity(
    name="emp_id",
    join_keys=["emp_id"],
    description="Unique employee identifier",
)


# Offline feature source in MinIO
employee_churn_source = FileSource(
    name="employee_churn_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL,
)


# Feature View
employee_churn_features = FeatureView(
    name="employee_churn_features",
    entities=[emp_id],
    ttl=DEFAULT_FEATURE_TTL,
    schema=[
        # Rolling behavioral features
        Field(name="avg_daily_hours_7d", dtype=Float64),
        Field(name="avg_daily_hours_30d", dtype=Float64),
        Field(name="overtime_days_7d", dtype=Int64),
        Field(name="weekend_work_days_30d", dtype=Int64),
        Field(name="avg_billable_ratio_30d", dtype=Float64),

        # Employee profile
        Field(name="department", dtype=String),
        Field(name="seniority_level", dtype=String),
        Field(name="work_mode", dtype=String),
        Field(name="compa_ratio", dtype=Float64),
        Field(name="tenure_years", dtype=Float64),
        Field(name="months_since_promotion", dtype=Float64),
        Field(name="distance_km", dtype=Float64),

        # Daily activity
        Field(name="daily_hours", dtype=Float64),

        # Employee surveys
        Field(name="enps_score", dtype=Float64),
        Field(name="work_life_balance", dtype=Float64),
        Field(name="compensation_fairness", dtype=Float64),
        Field(name="manager_support", dtype=Float64),
        Field(name="career_growth", dtype=Float64),
    ],
    online=True,
    source=employee_churn_source,
)
