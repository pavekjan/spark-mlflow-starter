"""Milestone 2 tests: metrics, temporal split, NULL-robust pipelines and the champion gate."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from src.common.feature_engineering import (
    CATEGORICAL_FEATURES,
    ENTITY_KEY,
    FEATURE_COLUMNS,
    TARGET_COL,
    TIMESTAMP_COL,
)
from src.common.training import (
    MODEL_FAMILIES,
    NUMERIC_FEATURES,
    best_profit_threshold,
    build_pipeline,
    business_profit,
    default_params,
    evaluate,
    features_and_target,
    temporal_split,
)


def make_training_frame(n_emp: int = 40, n_days: int = 150, seed: int = 3) -> pd.DataFrame:
    """Synthetic point-in-time feature frame with a learnable churn signal."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for i in range(n_emp):
        risk = rng.random()
        for d in days:
            row = {c: float(rng.normal(3, 1)) for c in NUMERIC_FEATURES}
            row.update(
                {
                    ENTITY_KEY: f"EMP_{i:04d}",
                    TIMESTAMP_COL: d,
                    "department": ["Data", "Sales", "Finance"][i % 3],
                    "seniority_level": ["Junior", "Senior"][i % 2],
                    "work_mode": "Hybrid",
                    "enps_score": 10 * (1 - risk) + rng.normal(0, 0.5),
                    "overtime_days_7d": int(rng.integers(0, 7)),
                    "weekend_work_days_30d": int(rng.integers(0, 5)),
                    TARGET_COL: int(rng.random() < 0.6 * risk**3),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_business_profit_formula() -> None:
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 1, 0])  # TP=1, FP=2
    assert business_profit(y_true, y_pred) == 1 * 13_000 - 2 * 2_000


def test_best_profit_threshold_prefers_profitable_cut() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.6, 0.55, 0.2, 0.1, 0.05])
    threshold, profit = best_profit_threshold(y_true, proba)
    assert profit == 2 * 13_000  # both churners flagged, no false positives
    assert 0.55 < threshold <= 0.6


def test_temporal_split_is_strictly_chronological() -> None:
    frame = make_training_frame(n_emp=5, n_days=60)
    split = temporal_split(frame, "2026-02-01")
    assert split.train[TIMESTAMP_COL].max() < pd.Timestamp("2026-02-01", tz="UTC")
    assert split.valid[TIMESTAMP_COL].min() >= pd.Timestamp("2026-02-01", tz="UTC")
    assert len(split.train) + len(split.valid) == len(frame)


@pytest.mark.parametrize("family", MODEL_FAMILIES)
def test_pipelines_survive_nulls_and_unseen_categories(family: str) -> None:
    frame = make_training_frame(n_emp=12, n_days=60)
    X, y = features_and_target(frame)
    pipe = build_pipeline(family, default_params(family, y)).fit(X, y)

    X_prod = X.head(50).copy()
    X_prod.loc[X_prod.index[:10], "enps_score"] = np.nan  # T2-style upstream bug
    X_prod.loc[X_prod.index[:5], "department"] = "BrandNewDepartment"
    proba = pipe.predict_proba(X_prod)[:, 1]
    assert not np.isnan(proba).any()
    assert list(X.columns) == FEATURE_COLUMNS
    assert all(X[c].dtype == object for c in CATEGORICAL_FEATURES)


def test_evaluate_reports_required_metrics() -> None:
    metrics = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.8, 0.6, 0.4]), 0.5)
    for key in ("roc_auc", "f1", "business_profit_eur", "decision_threshold"):
        assert key in metrics


def test_train_registers_champion_and_gate_blocks_equal_challenger(tmp_path, monkeypatch) -> None:
    """End-to-end M2 with a local MLflow registry; Feast is replaced by a synthetic frame."""
    import feast
    import mlflow

    frame = make_training_frame()
    spine_path = tmp_path / "spine.parquet"
    frame[[ENTITY_KEY, TIMESTAMP_COL, TARGET_COL]].to_parquet(spine_path, index=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(feast, "FeatureStore", lambda repo_path: object())

    train = importlib.import_module("src.02_train_model")
    monkeypatch.setattr(train, "fetch_training_frame", lambda store, spine: frame.copy())

    kwargs = {
        "entity_input": spine_path,
        "feast_repo": tmp_path,
        "experiment_name": "test-exp",
        "model_name": "test_churn_model",
        "champion_alias": "champion",
        "cutoff_date": "2026-04-15",
    }
    first = train.run(**kwargs)
    assert first["promoted"] is True and first["registered_version"] == 1
    assert set(first["models"]) == set(MODEL_FAMILIES)

    champion = mlflow.sklearn.load_model("models:/test_churn_model@champion")
    X, _ = features_and_target(frame.head(20))
    assert champion.predict_proba(X).shape == (20, 2)

    second = train.run(**kwargs)  # identical data -> identical challenger -> no promotion
    assert second["promoted"] is False
    client = mlflow.tracking.MlflowClient()
    assert str(client.get_model_version_by_alias("test_churn_model", "champion").version) == "1"
