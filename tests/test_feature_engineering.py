"""Feature pipeline tests (build_features): rolling windows, leak-freedom, schema and a
local Feast round trip."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.feature_engineering import (
    ENTITY_KEY,
    FEATURE_TABLE_COLUMNS,
    ROLLING_FEATURES,
    TIMESTAMP_COL,
    build_features,
)

N_DAYS = 45

# Make Spark workers use the same interpreter as the test runner (set in Docker, not always in CI).
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def make_raw_frame(seed: int = 7) -> pd.DataFrame:
    """Two employees x 45 consecutive daily snapshots with the raw T0 schema."""
    rng = np.random.default_rng(seed)
    rows = []
    for emp_id, dept in (("EMP_0001", "Engineering"), ("EMP_0002", "Sales")):
        for day in pd.date_range("2026-01-01", periods=N_DAYS, freq="D", tz="UTC"):
            weekend = day.dayofweek >= 5
            hours = 0.0 if weekend and rng.random() < 0.8 else float(rng.uniform(5, 11))
            rows.append(
                {
                    ENTITY_KEY: emp_id,
                    TIMESTAMP_COL: day,
                    "department": dept,
                    "seniority_level": "Mid",
                    "work_mode": "Hybrid",
                    "compa_ratio": 1.0,
                    "tenure_years": 3.0,
                    "months_since_promotion": 12.0,
                    "distance_km": 10.0,
                    "daily_hours": hours,
                    "is_weekend_work": int(weekend and hours > 0),
                    "billable_ratio": float(rng.uniform(0, 1)),
                    "enps_score": 7.0,
                    "work_life_balance": 3.0,
                    "compensation_fairness": 3.0,
                    "manager_support": 3.0,
                    "career_growth": 3.0,
                    "churned_within_30d": 0,
                }
            )
    df = pd.DataFrame(rows)
    df["is_weekend_work"] = df["is_weekend_work"].astype("int32")
    # Same physical type as the seeded data (Spark cannot read nanosecond Parquet timestamps).
    df[TIMESTAMP_COL] = df[TIMESTAMP_COL].astype("datetime64[us, UTC]")
    return df


def pandas_reference(raw: pd.DataFrame) -> pd.DataFrame:
    """Independent pandas implementation of the rolling features (trailing windows)."""
    raw = raw.sort_values([ENTITY_KEY, TIMESTAMP_COL]).copy()
    grouped = raw.groupby(ENTITY_KEY)
    raw["overtime"] = (raw["daily_hours"] > 9.0).astype(int)
    out = raw[[ENTITY_KEY, TIMESTAMP_COL]].copy()
    out["avg_daily_hours_7d"] = grouped["daily_hours"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    out["avg_daily_hours_30d"] = grouped["daily_hours"].transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    )
    out["overtime_days_7d"] = raw.groupby(ENTITY_KEY)["overtime"].transform(
        lambda s: s.rolling(7, min_periods=1).sum()
    )
    out["weekend_work_days_30d"] = grouped["is_weekend_work"].transform(
        lambda s: s.rolling(30, min_periods=1).sum()
    )
    out["avg_billable_ratio_30d"] = grouped["billable_ratio"].transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    )
    return out.reset_index(drop=True)


@pytest.fixture(scope="module", autouse=True)
def spark():
    """One local[1] session; build_features reuses it via getOrCreate."""
    from src.common.spark_session import get_spark_session

    session = get_spark_session("test_feature_engineering", master="local[1]")
    yield session


def features(tmp_path: Path, batch: pd.DataFrame) -> pd.DataFrame:
    """Write a raw frame to Parquet and run it through the build_features interface."""
    batch_path = tmp_path / f"batch_{id(batch)}.parquet"
    batch.to_parquet(batch_path, index=False)
    return build_features(batch_path)


def naive(df: pd.DataFrame) -> pd.DataFrame:
    out = df[[ENTITY_KEY, TIMESTAMP_COL, *ROLLING_FEATURES]].copy()
    out[TIMESTAMP_COL] = out[TIMESTAMP_COL].dt.tz_localize(None)
    return out.reset_index(drop=True)


def test_rolling_features_match_pandas_reference(tmp_path: Path) -> None:
    raw = make_raw_frame()
    got = naive(features(tmp_path, raw))
    expected = pandas_reference(raw)
    expected[TIMESTAMP_COL] = expected[TIMESTAMP_COL].dt.tz_localize(None)
    assert len(got) == len(raw)
    for col in ROLLING_FEATURES:
        np.testing.assert_allclose(got[col].astype(float), expected[col].astype(float))


def test_rolling_features_are_leak_free(tmp_path: Path) -> None:
    """Changing FUTURE rows must not change features computed for earlier timestamps."""
    raw = make_raw_frame()
    cutoff = pd.Timestamp("2026-01-20", tz="UTC")
    tampered = raw.copy()
    future = tampered[TIMESTAMP_COL] > cutoff
    tampered.loc[future, "daily_hours"] = 23.0
    tampered.loc[future, "billable_ratio"] = 0.0
    tampered.loc[future, "is_weekend_work"] = 1

    base = naive(features(tmp_path, raw))
    changed = naive(features(tmp_path, tampered))
    past = base[TIMESTAMP_COL] <= cutoff.tz_localize(None)
    pd.testing.assert_frame_equal(base[past], changed[past])
    assert not base[~past].equals(changed[~past])  # sanity: future rows did change


def test_feature_table_schema(tmp_path: Path) -> None:
    raw = make_raw_frame()
    out = features(tmp_path, raw)
    assert len(out) == len(raw)
    assert set(FEATURE_TABLE_COLUMNS) <= set(out.columns)
    assert {"billable_ratio", "is_weekend_work"} <= set(out.columns)  # raw columns kept
    assert out["overtime_days_7d"].dtype == "int64"
    assert out["weekend_work_days_30d"].dtype == "int64"
    assert out["avg_daily_hours_7d"].dtype == "float64"
    assert str(out[TIMESTAMP_COL].dt.tz) == "UTC"


def test_build_features_local_feast_round_trip(tmp_path: Path, monkeypatch) -> None:
    """Run Milestone 1 end-to-end against a local Feast repo (file registry + SQLite)."""
    raw_path = tmp_path / "raw.parquet"
    make_raw_frame().to_parquet(raw_path, index=False)
    offline_uri = str(tmp_path / "offline" / "employee_churn_features.parquet")

    repo = tmp_path / "feature_repo"
    repo.mkdir()
    (repo / "feature_store.yaml").write_text(
        "project: corptech_churn_mlops_test\n"
        "provider: local\n"
        f"registry: {tmp_path / 'registry.db'}\n"
        "online_store:\n"
        "  type: sqlite\n"
        f"  path: {tmp_path / 'online.db'}\n"
        "offline_store:\n"
        "  type: duckdb\n"
        "entity_key_serialization_version: 3\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("FEAST_OFFLINE_FEATURES_URI", offline_uri)
    import feature_repo.features as feast_defs

    importlib.reload(feast_defs)
    try:
        build = importlib.import_module("src.01_build_features")
        features = build.run(
            input_path=raw_path,
            output_uri=offline_uri,
            feast_repo=repo,
            verify_sample_size=50,
        )

        # Training must read back the same values through Feast.
        train = importlib.import_module("src.02_train_model")
        loaded, names = train.load_training_data(raw_path, repo)
        pd.testing.assert_frame_equal(
            loaded.sort_values([ENTITY_KEY, TIMESTAMP_COL], ignore_index=True)[names],
            features[names],
            check_dtype=False,
        )
    finally:
        monkeypatch.delenv("FEAST_OFFLINE_FEATURES_URI")
        importlib.reload(feast_defs)

    assert len(features) == 2 * N_DAYS
    stored = pd.read_parquet(offline_uri)
    assert str(stored[TIMESTAMP_COL].dt.tz) == "UTC"
    assert stored[ROLLING_FEATURES].notna().all().all()
