"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Pipeline:
1. Read the raw daily snapshots (default ``data/raw_T0_train.parquet``) with PySpark.
2. Compute leak-free rolling 7d / 30d behavioural features per ``emp_id`` with
   ``Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-N, 0)``
   (shared logic in ``src/common/feature_engineering.py``, reused by batch inference).
3. Write the offline feature table as a single UTC-timestamped Parquet file to MinIO
   (``s3://feast-offline/features/employee_churn_features.parquet``).
4. Unless ``--skip-materialize``: ``feast apply`` the definitions, materialize the latest
   values into Redis and verify point-in-time-correct historical + online retrieval.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from feature_repo.features import OFFLINE_FEATURES_URI
from src.common.config import Settings
from src.common.feature_engineering import (
    CREATED_TIMESTAMP_COL,
    ENTITY_KEY,
    FEATURE_COLUMNS,
    ROLLING_FEATURES,
    TIMESTAMP_COL,
    compute_rolling_features,
    select_feature_table,
)
from src.common.spark_session import get_spark_session

FEATURE_VIEW_NAME = "employee_churn_features"
FEATURE_REFS = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_COLUMNS]


# --------------------------------------------------------------------------------------
# 1-2. PySpark feature engineering
# --------------------------------------------------------------------------------------
def build_feature_frame(input_path: Path) -> pd.DataFrame:
    """Compute rolling features in PySpark and return them as a UTC-aware pandas frame."""
    spark = get_spark_session("01_build_features")
    raw_df = spark.read.parquet(str(input_path))
    features_sdf = select_feature_table(compute_rolling_features(raw_df))

    # Hand the result over to pandas via a temporary Parquet file: fast, and independent of
    # Spark<->Arrow JVM quirks (toPandas() with Arrow breaks on some Java versions).
    with tempfile.TemporaryDirectory(prefix="features_") as tmp_dir:
        features_sdf.coalesce(1).write.mode("overwrite").parquet(tmp_dir + "/out")
        features_pdf = pd.read_parquet(tmp_dir + "/out")
    features_pdf = features_pdf.sort_values([ENTITY_KEY, TIMESTAMP_COL], ignore_index=True)

    # Spark returns naive timestamps in the session time zone (UTC) -> make them tz-aware.
    for col in (TIMESTAMP_COL, CREATED_TIMESTAMP_COL):
        ts = pd.to_datetime(features_pdf[col])
        ts = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
        features_pdf[col] = ts

    print(
        f"[features] {len(features_pdf):,} rows | {features_pdf[ENTITY_KEY].nunique():,} "
        f"employees | {features_pdf[TIMESTAMP_COL].min().date()} -> "
        f"{features_pdf[TIMESTAMP_COL].max().date()}"
    )
    print(features_pdf[ROLLING_FEATURES].describe().round(2).to_string())
    return features_pdf


# --------------------------------------------------------------------------------------
# 3. Offline store (MinIO)
# --------------------------------------------------------------------------------------
def write_offline_table(features_pdf: pd.DataFrame, output_uri: str) -> None:
    """Write the feature table as one Parquet file to MinIO (s3://) or a local path."""
    if output_uri.startswith("s3://"):
        settings = Settings.from_env()
        storage_options = {
            "key": settings.aws_access_key_id,
            "secret": settings.aws_secret_access_key,
            "client_kwargs": {"endpoint_url": settings.s3_endpoint_url},
        }
        features_pdf.to_parquet(output_uri, index=False, storage_options=storage_options)
    else:
        Path(output_uri).parent.mkdir(parents=True, exist_ok=True)
        features_pdf.to_parquet(output_uri, index=False)
    print(f"[offline] wrote {len(features_pdf):,} rows -> {output_uri}")


# --------------------------------------------------------------------------------------
# 4. Feast apply, materialize & verification
# --------------------------------------------------------------------------------------
def apply_and_materialize(feast_repo: Path, features_pdf: pd.DataFrame):
    """Register Feast objects and load the latest feature values into Redis."""
    from feast import FeatureStore

    from feature_repo.features import (
        employee,
        employee_churn_features,
        employee_features_source,
    )

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_features_source, employee_churn_features])
    print("[feast] applied entity 'employee' + feature view 'employee_churn_features'")

    start = features_pdf[TIMESTAMP_COL].min().to_pydatetime()
    end = features_pdf[TIMESTAMP_COL].max().to_pydatetime() + timedelta(days=1)
    t0 = time.perf_counter()
    store.materialize(start_date=start, end_date=end, feature_views=[FEATURE_VIEW_NAME])
    print(f"[feast] materialized {start.date()} -> {end.date()} in {time.perf_counter() - t0:.1f}s")
    return store


def verify_point_in_time(store, features_pdf: pd.DataFrame, sample_size: int) -> None:
    """Prove historical retrieval is point-in-time correct and leak-free.

    1. Exact timestamps: every entity row must get the feature row with the SAME timestamp.
    2. Leakage probe: shifting the entity timestamp to +12 h (before the next daily snapshot)
       must still return the same-day values - never the next day's (future) row.
    """
    sample = features_pdf.sample(n=min(sample_size, len(features_pdf)), random_state=42)
    expected = sample[[ENTITY_KEY, TIMESTAMP_COL, *ROLLING_FEATURES]].reset_index(drop=True)

    for label, offset in (("exact timestamp", timedelta(0)), ("+12h probe", timedelta(hours=12))):
        entity_df = expected[[ENTITY_KEY, TIMESTAMP_COL]].copy()
        entity_df[TIMESTAMP_COL] = entity_df[TIMESTAMP_COL] + offset

        hist = store.get_historical_features(entity_df=entity_df, features=FEATURE_REFS).to_df()
        assert len(hist) == len(entity_df), f"row count changed: {len(hist)} != {len(entity_df)}"

        hist[TIMESTAMP_COL] = pd.to_datetime(hist[TIMESTAMP_COL], utc=True) - offset
        merged = expected.merge(hist, on=[ENTITY_KEY, TIMESTAMP_COL], suffixes=("_exp", ""))
        assert len(merged) == len(expected), "could not align historical rows with entity rows"
        for col in ROLLING_FEATURES:
            got = merged[col].astype(float).to_numpy()
            exp = merged[f"{col}_exp"].astype(float).to_numpy()
            assert not np.isnan(got).any(), f"{col}: NULLs returned by point-in-time join"
            assert np.allclose(got, exp), f"{col}: values differ -> possible leakage"
        print(f"[verify] historical ({label}): {len(hist):,} rows, all rolling features match")


def verify_online(store, features_pdf: pd.DataFrame, emp_id: str | None = None) -> None:
    """Fetch the latest feature vector for one employee from Redis."""
    emp_id = emp_id or features_pdf[ENTITY_KEY].iloc[0]
    online = store.get_online_features(
        features=FEATURE_REFS, entity_rows=[{ENTITY_KEY: emp_id}]
    ).to_dict()
    missing = [col for col in ROLLING_FEATURES if online[col][0] is None]
    assert not missing, f"online store returned NULL for {missing} (emp_id={emp_id})"
    latest = features_pdf[features_pdf[ENTITY_KEY] == emp_id].iloc[-1]
    print(f"[verify] online (Redis) features for {emp_id} (latest {latest[TIMESTAMP_COL].date()}):")
    for col in ROLLING_FEATURES:
        print(f"    {col:<24} online={online[col][0]!s:<22} offline_latest={latest[col]}")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
    verify_sample_size: int = 2000,
) -> pd.DataFrame:
    """Compute PySpark rolling features and materialize them into Feast."""
    features_pdf = build_feature_frame(input_path)
    write_offline_table(features_pdf, output_uri)

    if skip_materialize:
        print("[feast] --skip-materialize set: skipping apply/materialize/verification")
        return features_pdf

    store = apply_and_materialize(feast_repo, features_pdf)
    verify_point_in_time(store, features_pdf, verify_sample_size)
    verify_online(store, features_pdf)
    print("Milestone 1 complete.")
    return features_pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    parser.add_argument(
        "--verify-sample-size",
        type=int,
        default=2000,
        help="Number of entity rows used for the point-in-time verification (default: 2000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
        verify_sample_size=args.verify_sample_size,
    )
