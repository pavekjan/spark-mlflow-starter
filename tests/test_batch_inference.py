"""Milestone 3: decoupled scoring of a raw batch through the MLflow registry."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline
from test_feature_engineering import make_raw_frame

from src.common.drift import ENPS_MISSING_THRESHOLD, MONITORED_COLUMNS
from src.common.feature_engineering import CATEGORICAL_FEATURES, FEATURE_COLUMNS, build_features

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_URI = "models:/churn@champion"

infer = importlib.import_module("src.03_batch_inference")
monitor = importlib.import_module("src.04_drift_monitoring")
train = importlib.import_module("src.02_train_model")


def raw_batch() -> pd.DataFrame:
    return make_raw_frame().assign(hourly_rate_eur=50.0)


@pytest.fixture()
def champion(tmp_path, monkeypatch):
    """Register a small LightGBM pipeline as @champion in a local SQLite registry."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("t", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("t")

    path = tmp_path / "train.parquet"
    raw_batch().to_parquet(path, index=False)
    X = build_features(path)[FEATURE_COLUMNS]
    numeric = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
    X = X.astype({c: "float64" for c in numeric})
    y = (X["daily_hours"] > 8).astype(int)
    pipeline = Pipeline(
        [
            ("preprocessor", train.create_preprocessor(FEATURE_COLUMNS)),
            ("classifier", LGBMClassifier(n_estimators=5, min_child_samples=5, verbosity=-1)),
        ]
    ).fit(X, y)
    model = train.with_threshold(pipeline, 0.4, X, y)
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X, model.predict(X)),
            skops_trusted_types=train.TRUSTED_TYPES,
        )
    version = mlflow.register_model(info.model_uri, "churn")
    MlflowClient().set_registered_model_alias("churn", "champion", version.version)
    yield version
    mlflow.set_tracking_uri(previous)


def test_scores_batch_with_missing_enps(champion, tmp_path: Path) -> None:
    """The T2 failure mode: 15% NULL enps_score must be scored, not crash."""
    raw = raw_batch()
    n_null = int(len(raw) * 0.15)
    raw.loc[: n_null - 1, "enps_score"] = np.nan
    raw = raw.drop(columns="churned_within_30d")
    raw.to_parquet(tmp_path / "batch.parquet", index=False)

    out = tmp_path / "scored.parquet"
    infer.run(tmp_path / "batch.parquet", out, "T2_drift", MODEL_URI)
    scored = pd.read_parquet(out)

    assert len(scored) == len(raw)
    assert {"emp_id", "event_timestamp", *MONITORED_COLUMNS} <= set(scored.columns)
    assert scored["enps_score"].isna().sum() == n_null  # the NULLs stay visible to monitoring
    assert scored["prediction_proba"].between(0, 1).all()
    expected = (scored["prediction_proba"] >= 0.4).astype("int32")  # threshold from the registry
    pd.testing.assert_series_equal(scored["prediction"], expected, check_names=False)
    assert set(scored["model_run_id"]) == {champion.run_id}


def test_find_missing_shares_reports_only_features_above_threshold() -> None:
    features = pd.DataFrame(
        {
            "enps_score": [np.nan] * 15 + [1.0] * 85,
            "daily_hours": [np.nan] * 5 + [8.0] * 95,  # exactly 5%: not reported
            "tenure_years": [2.0] * 100,
        }
    )
    assert infer.find_missing_shares(features) == {"enps_score": pytest.approx(0.15)}
    assert infer.MISSING_SHARE_THRESHOLD == ENPS_MISSING_THRESHOLD

    
def test_monitoring_rejects_batches_scored_by_another_model(champion) -> None:
    frame = pd.DataFrame({"model_run_id": [champion.run_id] * 2})
    monitor.check_scored_by_champion("current", frame, champion.run_id)
    with pytest.raises(ValueError, match="scored by model run"):
        monitor.check_scored_by_champion("current", frame, "another-run")


def test_inference_does_not_import_training_code() -> None:
    tree = ast.parse((REPO_ROOT / "src/03_batch_inference.py").read_text("utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert {m for m in imported if m.startswith("src")} == {
        "src.common.config",
        "src.common.feature_engineering",
    }
    assert not {m for m in imported if m.startswith(("sklearn", "lightgbm"))}
