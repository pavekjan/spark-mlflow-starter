"""Shared Milestone 2 helpers: Feast training data, temporal split, pipelines and metrics.

Used by both ``notebooks/sandbox.ipynb`` (exploration) and ``src/02_train_model.py``
(production training) so the experiment and the production run use identical code.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.feature_engineering import (
    CATEGORICAL_FEATURES,
    ENTITY_KEY,
    FEATURE_COLUMNS,
    TARGET_COL,
    TIMESTAMP_COL,
)

FEATURE_VIEW_NAME = "employee_churn_features"
FEATURE_REFS = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_COLUMNS]
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]

# Business Profit (EUR) = TP * 13,000 - FP * 2,000
RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0

MODEL_FAMILIES = ("logistic_regression", "lightgbm")


# --------------------------------------------------------------------------------------
# Training data from Feast (point-in-time correct)
# --------------------------------------------------------------------------------------
def load_entity_spine(entity_input) -> pd.DataFrame:
    """Labelled spine ``(emp_id, event_timestamp, churned_within_30d)`` from raw T0."""
    spine = pd.read_parquet(entity_input, columns=[ENTITY_KEY, TIMESTAMP_COL, TARGET_COL])
    spine[TIMESTAMP_COL] = pd.to_datetime(spine[TIMESTAMP_COL], utc=True)
    return spine.sort_values([ENTITY_KEY, TIMESTAMP_COL], ignore_index=True)


def fetch_training_frame(
    store, spine: pd.DataFrame, employees_per_chunk: int = 100, verbose: bool = True
) -> pd.DataFrame:
    """Point-in-time join of the spine with Feast features, chunked by employee.

    Feast's local (dask) offline store joins every entity row with the employee's whole
    feature history before filtering by timestamp. For the full T0 spine that would be
    ~37M intermediate rows, so we query in chunks of employees to keep memory bounded.
    """
    employees = spine[ENTITY_KEY].unique()
    parts = []
    t0 = time.perf_counter()
    for start in range(0, len(employees), employees_per_chunk):
        chunk_ids = employees[start : start + employees_per_chunk]
        entity_df = spine[spine[ENTITY_KEY].isin(chunk_ids)]
        part = store.get_historical_features(entity_df=entity_df, features=FEATURE_REFS).to_df()
        parts.append(part)
        if verbose:
            done = min(start + employees_per_chunk, len(employees))
            print(f"  [feast] {done:>5}/{len(employees)} employees", end="\r", flush=True)
    frame = pd.concat(parts, ignore_index=True)
    frame[TIMESTAMP_COL] = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
    frame = frame.sort_values([ENTITY_KEY, TIMESTAMP_COL], ignore_index=True)
    if verbose:
        elapsed = time.perf_counter() - t0
        print(f"\n  [feast] historical features: {len(frame):,} rows in {elapsed:.0f}s")
    assert len(frame) == len(spine), f"point-in-time join changed row count: {len(frame)}"
    return frame


# --------------------------------------------------------------------------------------
# Temporal split
# --------------------------------------------------------------------------------------
@dataclass
class TemporalSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    cutoff: pd.Timestamp

    def describe(self) -> str:
        lines = []
        for name, part in (("train", self.train), ("valid", self.valid)):
            pos = int(part[TARGET_COL].sum())
            churners = part.loc[part[TARGET_COL] == 1, ENTITY_KEY].nunique()
            lines.append(
                f"  {name:<5}: {len(part):>7,} rows | {pos:>5,} positives "
                f"({pos / max(len(part), 1):.2%}) | {churners} churned employees | "
                f"{part[TIMESTAMP_COL].min().date()} -> {part[TIMESTAMP_COL].max().date()}"
            )
        return "\n".join(lines)


def temporal_split(frame: pd.DataFrame, cutoff_date: str) -> TemporalSplit:
    """Strict chronological split: train < cutoff <= validation (never a random split)."""
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    train = frame[frame[TIMESTAMP_COL] < cutoff].reset_index(drop=True)
    valid = frame[frame[TIMESTAMP_COL] >= cutoff].reset_index(drop=True)
    assert train[TIMESTAMP_COL].max() < valid[TIMESTAMP_COL].min(), "temporal split overlaps"
    return TemporalSplit(train=train, valid=valid, cutoff=cutoff)


def features_and_target(part: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Model input matrix with stable column order and dtypes, plus the target vector."""
    X = part[FEATURE_COLUMNS].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object")
    for col in NUMERIC_FEATURES:
        X[col] = X[col].astype("float64")
    return X, part[TARGET_COL].astype(int).to_numpy()


# --------------------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------------------
def _preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def default_params(model_family: str, y_train: np.ndarray) -> dict:
    if model_family == "logistic_regression":
        return {"C": 0.5, "class_weight": "balanced", "max_iter": 2000}
    if model_family == "lightgbm":
        pos = max(int(y_train.sum()), 1)
        return {
            "n_estimators": 400,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "scale_pos_weight": round((len(y_train) - pos) / pos, 2),
            "random_state": 42,
            "verbose": -1,
        }
    raise ValueError(f"unknown model family {model_family!r}, choose from {MODEL_FAMILIES}")


def build_pipeline(model_family: str, params: dict) -> Pipeline:
    """Preprocessing (median/most-frequent imputation + one-hot) + classifier.

    The imputers make the model robust to NULLs in production (e.g. 15% NULL ``enps_score``
    in T2), so batch inference does not crash on upstream data-quality bugs.
    """
    if model_family == "logistic_regression":
        clf = LogisticRegression(**params)
        return Pipeline([("prep", _preprocessor(scale=True)), ("clf", clf)])
    if model_family == "lightgbm":
        from lightgbm import LGBMClassifier

        return Pipeline([("prep", _preprocessor(scale=False)), ("clf", LGBMClassifier(**params))])
    raise ValueError(f"unknown model family {model_family!r}, choose from {MODEL_FAMILIES}")


# --------------------------------------------------------------------------------------
# Metrics & threshold tuning
# --------------------------------------------------------------------------------------
def business_profit(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Business Profit (EUR) = TP * 13,000 - FP * 2,000."""
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR


def best_profit_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Decision threshold maximizing business profit (searched on a 0.01 grid)."""
    best_t, best_profit = 0.5, -np.inf
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        profit = business_profit(y_true, (proba >= t).astype(int))
        if profit > best_profit:
            best_t, best_profit = float(t), profit
    return best_t, float(best_profit)


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "business_profit_eur": business_profit(y_true, y_pred),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "flagged_share": float(y_pred.mean()),
        "decision_threshold": float(threshold),
    }


def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Importance per transformed feature (LightGBM gain or |LogReg coefficient|)."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "booster_"):
        values = clf.booster_.feature_importance(importance_type="gain")
    else:
        values = np.abs(clf.coef_.ravel())
    return pd.Series(values, index=names).sort_values(ascending=False)
