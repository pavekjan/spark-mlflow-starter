"""Business Profit metric, champion gate, and profit-tuned threshold."""

from __future__ import annotations

import importlib

import numpy as np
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

    model, threshold, _ = train.tune_profit_threshold(
        LogisticRegression(class_weight="balanced"), X, y
    )

    assert isinstance(model, FixedThresholdClassifier)
    assert model.threshold == threshold
    proba = model.predict_proba(X)[:, 1]
    np.testing.assert_array_equal(model.predict(X), (proba >= threshold).astype(int))
