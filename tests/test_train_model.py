"""Business Profit metric, champion gate, and profit-tuned threshold."""

from __future__ import annotations

import importlib

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import FixedThresholdClassifier

train = importlib.import_module("src.02_train_model")


def test_business_profit_formula() -> None:
    y_true = [1, 1, 0, 0, 0]
    y_pred = [1, 0, 1, 1, 0]  # TP=1, FP=2
    assert train.business_profit(y_true, y_pred) == 13_000 - 2 * 2_000


def test_higher_profit_beats_champion_despite_lower_auc() -> None:
    assert train.challenger_beats_champion(1_000, 0.70, 0, 0.90)


def test_lower_profit_loses_despite_higher_auc() -> None:
    assert not train.challenger_beats_champion(0, 0.99, 1_000, 0.70)


def test_profit_outside_tie_tolerance_ignores_auc() -> None:
    assert train.challenger_beats_champion(1_000.6, 0.50, 1_000.0, 0.90)
    assert not train.challenger_beats_champion(1_000.0, 0.90, 1_000.6, 0.50)


def test_equal_profit_uses_roc_auc() -> None:
    assert train.challenger_beats_champion(1_000, 0.81, 1_000.4, 0.80)
    assert not train.challenger_beats_champion(1_000, 0.80, 1_000.4, 0.81)


def test_equal_profit_and_auc_keeps_champion() -> None:
    assert not train.challenger_beats_champion(1_000, 0.80, 1_000, 0.80)


def test_tuned_threshold_travels_with_model() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 2))
    y = (X[:, 0] + rng.normal(scale=0.5, size=3000) > 2.0).astype(int)

    fitted, thresholds = train.tune_profit_threshold(
        LogisticRegression(class_weight="balanced"), X, y
    )

    assert set(thresholds) == {"default", "profit_tuned"}
    assert thresholds["default"][0] == 0.5
    assert thresholds["profit_tuned"][1] >= thresholds["default"][1]  # CV profit
    for threshold, _ in thresholds.values():
        model = train.with_threshold(fitted, threshold, X, y)
        assert isinstance(model, FixedThresholdClassifier)
        proba = model.predict_proba(X)[:, 1]
        np.testing.assert_array_equal(proba, fitted.predict_proba(X)[:, 1])  # no refit
        np.testing.assert_array_equal(model.predict(X), (proba >= threshold).astype(int))


def test_select_best_uses_the_gate_rule() -> None:
    def result(name: str, profit: float, auc: float) -> dict:
        return {"name": name, "metrics": {"business_profit_eur": profit, "roc_auc": auc}}

    results = [result("a", 1_000, 0.70), result("b", 5_000, 0.60), result("c", 5_000, 0.65)]
    assert train.select_best(results)["name"] == "c"


@pytest.fixture()
def registry(tmp_path):
    """Real MLflow tracking + registry in SQLite, so the gate runs without Docker."""
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment("gate", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("gate")
    yield MlflowClient()
    mlflow.set_tracking_uri(previous)


def test_champion_gate_moves_alias_only_for_a_better_model(registry) -> None:
    X = pd.DataFrame({"x": np.linspace(-1, 1, 200)})
    y = pd.Series((X["x"] > 0.5).astype(int))

    def candidate(threshold: float) -> dict:
        fitted = LogisticRegression(C=1e3).fit(X, y)
        model = train.with_threshold(fitted, threshold, X, y)
        metrics = train.evaluate_model(model, X, y)
        with mlflow.start_run() as run:
            mlflow.log_metrics(metrics)
            info = mlflow.sklearn.log_model(
                model, name="model", skops_trusted_types=train.TRUSTED_TYPES
            )
        return {
            "name": f"LR {threshold}",
            "family": "LR",
            "threshold": threshold,
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "metrics": metrics,
        }

    def gate(cand: dict) -> str | None:
        return train.promote_champion(cand, "churn", "champion", X, y)

    def champion_run() -> str:
        return registry.get_model_version_by_alias("churn", "champion").run_id

    weak, good = candidate(0.001), candidate(0.5)
    assert weak["metrics"]["business_profit_eur"] < good["metrics"]["business_profit_eur"]

    assert gate(weak) is not None  # no champion yet -> first model is promoted
    assert champion_run() == weak["run_id"]
    assert gate(good) is not None  # higher profit wins
    assert champion_run() == good["run_id"]
    assert gate(weak) is None  # lower profit is rejected
    assert gate(candidate(0.5)) is None  # an equal model keeps the champion
    assert champion_run() == good["run_id"]
    assert registry.get_run(weak["run_id"]).data.tags["champion_gate"].startswith("rejected")
