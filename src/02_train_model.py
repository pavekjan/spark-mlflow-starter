"""Milestone 2: leak-free training via Feast, MLflow tracking and the @champion gate.

1. Join the labelled T0 spine with point-in-time-correct features from Feast.
2. Split strictly by time at ``--cutoff-date`` (train < cutoff <= validation).
3. Fit Logistic Regression and LightGBM. Log each with two decision thresholds: the default
   0.5 and one tuned for Business Profit by chronological CV inside the training period.
4. Move ``@champion`` only if the best logged candidate beats the current champion.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, make_scorer, roc_auc_score
from sklearn.model_selection import (
    FixedThresholdClassifier,
    TimeSeriesSplit,
    TunedThresholdClassifierCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config import Settings

RETENTION_SAVINGS_EUR = 13_000.0
INTERVENTION_COST_EUR = 2_000.0
# Logged profits are whole euros; treat a gap of at most this as a tie.
PROFIT_TIE_EUR = 0.5

FEATURE_VIEW = "employee_churn_features"
TARGET = "churned_within_30d"
BATCH_SIZE = 20

CATEGORICAL_FEATURES = [
    "department",
    "seniority_level",
    "work_mode",
]

# Threshold search: candidate thresholds per model and chronological CV folds on the
# training period only (validation stays untouched for the champion gate).
THRESHOLD_CANDIDATES = 200
THRESHOLD_CV_SPLITS = 3
DEFAULT_THRESHOLD = 0.5

TRUSTED_TYPES = [
    "numpy.dtype",
    "collections.OrderedDict",
    "collections.defaultdict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]


def load_training_data(
    entity_input: Path,
    feast_repo: Path,
):
    """Retrieve point-in-time-correct features from Feast."""

    store = FeatureStore(repo_path=str(feast_repo))

    entity_df = pd.read_parquet(
        entity_input,
        columns=[
            "emp_id",
            "event_timestamp",
            TARGET,
        ],
    )

    entity_df["event_timestamp"] = pd.to_datetime(
        entity_df["event_timestamp"],
        utc=True,
    )

    feature_view = store.get_feature_view(FEATURE_VIEW)

    feature_names = [field.name for field in feature_view.features]

    feature_refs = [f"{FEATURE_VIEW}:{name}" for name in feature_names]

    employee_ids = entity_df["emp_id"].unique()

    total_batches = (len(employee_ids) + BATCH_SIZE - 1) // BATCH_SIZE

    parts = []

    print("Loading historical features...", flush=True)

    for i in range(0, len(employee_ids), BATCH_SIZE):
        ids = employee_ids[i : i + BATCH_SIZE]

        batch = entity_df[entity_df["emp_id"].isin(ids)].copy()

        result = store.get_historical_features(
            entity_df=batch,
            features=feature_refs,
        ).to_df()

        assert len(result) == len(batch)

        parts.append(result)

        print(
            f"Batch {i // BATCH_SIZE + 1}/{total_batches}: {len(result)} rows loaded",
            flush=True,
        )

    df = pd.concat(parts, ignore_index=True)

    assert len(df) == len(entity_df)

    assert not df.duplicated(["emp_id", "event_timestamp"]).any()

    df["event_timestamp"] = pd.to_datetime(
        df["event_timestamp"],
        utc=True,
    )

    # Use float64 for numerical features to support missing
    # values and stable MLflow input signatures.
    for name in feature_names:
        if name not in CATEGORICAL_FEATURES:
            df[name] = df[name].astype("float64")

    print("Dataset shape:", df.shape)

    return df, feature_names


def create_preprocessor(feature_names):
    """Create preprocessing pipeline."""

    numerical_features = [name for name in feature_names if name not in CATEGORICAL_FEATURES]

    numerical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        [
            (
                "num",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "cat",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def business_profit(y_true, y_pred) -> float:
    """Business Profit (EUR) = TP * 13,000 - FP * 2,000."""

    _, fp, _, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return float(tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR)


def challenger_beats_champion(
    candidate_profit: float,
    candidate_auc: float,
    champion_profit: float,
    champion_auc: float,
) -> bool:
    """Return whether the candidate should replace @champion.

    Higher business_profit_eur wins. Profits within 0.5 EUR count as a tie,
    and then the higher roc_auc wins. Equal profit and equal ROC-AUC keep
    the current champion.
    """

    profits_tie = math.isclose(
        candidate_profit,
        champion_profit,
        rel_tol=0.0,
        abs_tol=PROFIT_TIE_EUR,
    )

    if not profits_tie:
        return candidate_profit > champion_profit

    return candidate_auc > champion_auc


def tune_profit_threshold(pipeline, X_train, y_train):
    """Fit the pipeline and find the decision threshold that maximizes Business Profit.

    The threshold is chosen with chronological CV inside the training period
    (X_train must be sorted by event_timestamp). Returns the pipeline refit on all
    training rows and the mean CV profit for the default and the tuned threshold.
    """

    tuner = TunedThresholdClassifierCV(
        pipeline,
        scoring=make_scorer(business_profit),
        thresholds=THRESHOLD_CANDIDATES,
        cv=TimeSeriesSplit(n_splits=THRESHOLD_CV_SPLITS),
        refit=True,
        store_cv_results=True,
    ).fit(X_train, y_train)

    curve = tuner.cv_results_
    default_profit = np.interp(DEFAULT_THRESHOLD, curve["thresholds"], curve["scores"])

    return tuner.estimator_, {
        "default": (DEFAULT_THRESHOLD, float(default_profit)),
        "profit_tuned": (float(tuner.best_threshold_), float(tuner.best_score_)),
    }


def with_threshold(fitted_pipeline, threshold, X_train, y_train):
    """Wrap a fitted pipeline with a fixed decision threshold (no refit).

    The threshold travels with the registered model, so inference only calls predict().
    """

    return FixedThresholdClassifier(
        FrozenEstimator(fitted_pipeline),
        threshold=threshold,
        response_method="predict_proba",
    ).fit(X_train, y_train)


def evaluate_model(model, X_val, y_val):
    """Calculate validation and business metrics."""

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = model.predict(X_val)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "f1": float(
            f1_score(
                y_val,
                predictions,
                zero_division=0,
            )
        ),
        "business_profit_eur": business_profit(y_val, predictions),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }


def log_feature_importance(model, model_name):
    """Create and log feature importance figure."""

    names = model.named_steps["preprocessor"].get_feature_names_out()

    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
    else:
        importance = np.abs(classifier.coef_[0])

    importance_df = pd.Series(
        importance,
        index=names,
    ).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(11, 7))

    importance_df.head(15).sort_values().plot.barh(
        ax=ax,
    )

    ax.set_title(f"Feature Importance - {model_name}")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    mlflow.log_figure(
        fig,
        "feature_importance.png",
    )

    plt.close(fig)


def train_family(model_name, classifier, feature_names, X_train, y_train, X_val, y_val, cutoff):
    """Fit one model family once and log one candidate per threshold strategy."""

    print(f"\nTraining {model_name}...", flush=True)

    pipeline = Pipeline(
        [
            ("preprocessor", create_preprocessor(feature_names)),
            ("classifier", classifier),
        ]
    )
    fitted, thresholds = tune_profit_threshold(pipeline, X_train, y_train)

    return [
        log_candidate(
            model_name=model_name,
            strategy=strategy,
            model=with_threshold(fitted, threshold, X_train, y_train),
            cv_profit=cv_profit,
            feature_names=feature_names,
            X_train=X_train,
            X_val=X_val,
            y_val=y_val,
            cutoff_date=cutoff,
        )
        for strategy, (threshold, cv_profit) in thresholds.items()
    ]


def log_candidate(
    model_name,
    strategy,
    model,
    cv_profit,
    feature_names,
    X_train,
    X_val,
    y_val,
    cutoff_date,
):
    """Evaluate one candidate on the validation window and log it as an MLflow run."""

    fitted = model.estimator.estimator  # FrozenEstimator wrapping the fitted pipeline
    name = f"{model_name} ({strategy})"

    with mlflow.start_run(run_name=name) as run:
        metrics = evaluate_model(
            model,
            X_val,
            y_val,
        )

        mlflow.log_params(fitted.named_steps["classifier"].get_params())

        mlflow.log_params(
            {
                "model_family": model_name,
                "cutoff_date": cutoff_date,
                "threshold_strategy": strategy,
                "threshold_cv_splits": THRESHOLD_CV_SPLITS,
                "training_rows": len(X_train),
                "validation_rows": len(X_val),
                "number_of_features": len(feature_names),
            }
        )

        mlflow.log_metrics(
            {
                **metrics,
                "decision_threshold": model.threshold,
                "cv_business_profit_eur": cv_profit,
            }
        )

        mlflow.log_dict(
            {"features": feature_names},
            "features.json",
        )

        log_feature_importance(fitted, model_name)

        print(f"\n{name}")
        print(f"Decision threshold: {model.threshold:.4f}")
        print(f"CV Business Profit (train period): {cv_profit:,.0f} EUR")
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")
        print(f"Business Profit: {metrics['business_profit_eur']:,.0f} EUR")

        example = X_train.head(10).copy()

        signature = infer_signature(
            example,
            model.predict(example),
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=example,
            serialization_format="skops",
            skops_trusted_types=TRUSTED_TYPES,
        )

        print("Model saved:", model_info.model_uri)

        return {
            "name": name,
            "family": model_name,
            "threshold": model.threshold,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "metrics": metrics,
        }


def select_best(results):
    """Best candidate of this run, by the same rule as the champion gate."""

    best = results[0]
    for result in results[1:]:
        if challenger_beats_champion(
            result["metrics"]["business_profit_eur"],
            result["metrics"]["roc_auc"],
            best["metrics"]["business_profit_eur"],
            best["metrics"]["roc_auc"],
        ):
            best = result
    return best


def promote_champion(
    candidate,
    model_name,
    champion_alias,
    X_val,
    y_val,
):
    """Promote candidate only if its logged metrics beat the current champion.

    Returns the new model version, or None when the current champion stays.
    """

    client = MlflowClient()

    candidate_profit = candidate["metrics"]["business_profit_eur"]
    candidate_auc = candidate["metrics"]["roc_auc"]

    print("\n" + "=" * 50)
    print("CHAMPION GATE")
    print("=" * 50)

    print("Candidate:", candidate["name"])
    print(f"Candidate profit: {candidate_profit:,.0f} EUR")
    print(f"Candidate ROC AUC: {candidate_auc:.4f}")

    try:
        champion_version = client.get_model_version_by_alias(
            model_name,
            champion_alias,
        )

    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        champion_version = None

    if champion_version is not None:
        prev_run = client.get_run(champion_version.run_id)
        logged = prev_run.data.metrics
        missing = [name for name in ("business_profit_eur", "roc_auc") if name not in logged]

        if missing:
            raise ValueError(
                f"Champion version {champion_version.version} is missing logged "
                f"metrics: {', '.join(missing)}. Alias was not changed."
            )

        champion_profit = float(logged["business_profit_eur"])
        champion_auc = float(logged["roc_auc"])

        print("Current champion version:", champion_version.version)
        print(f"Champion profit: {champion_profit:,.0f} EUR")
        print(f"Champion ROC AUC: {champion_auc:.4f}")

        if not challenger_beats_champion(
            candidate_profit,
            candidate_auc,
            champion_profit,
            champion_auc,
        ):
            print("Candidate did not outperform champion.")
            print("Keeping existing champion.")
            client.set_tag(
                candidate["run_id"],
                "champion_gate",
                f"rejected: v{champion_version.version} stays",
            )
            return None

    else:
        print("No existing champion found.")

    # Verify that the candidate can actually be loaded.
    loaded_candidate = mlflow.sklearn.load_model(candidate["model_uri"])

    loaded_metrics = evaluate_model(
        loaded_candidate,
        X_val,
        y_val,
    )

    if not np.isclose(loaded_metrics["business_profit_eur"], candidate_profit):
        raise RuntimeError("Reloaded model does not reproduce the logged profit.")

    # Register the winning model.
    version = mlflow.register_model(
        model_uri=candidate["model_uri"],
        name=model_name,
    )

    client.set_model_version_tag(
        model_name,
        version.version,
        "model_family",
        candidate["family"],
    )

    client.set_model_version_tag(
        model_name,
        version.version,
        "decision_threshold",
        f"{candidate['threshold']:.4f}",
    )

    client.set_model_version_tag(
        model_name,
        version.version,
        "business_profit_eur",
        str(candidate_profit),
    )

    # Assign production alias.
    client.set_registered_model_alias(
        name=model_name,
        alias=champion_alias,
        version=version.version,
    )
    client.set_tag(candidate["run_id"], "champion_gate", f"promoted: v{version.version}")

    print("New champion successfully promoted.")
    print("Registered model:", model_name)
    print("Model version:", version.version)
    print(f"Production URI: models:/{model_name}@{champion_alias}")
    return version.version


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Train candidates and select production champion."""

    settings = Settings.from_env()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    mlflow.set_experiment(experiment_name)

    # 1. Load historical features
    df, feature_names = load_training_data(
        entity_input,
        feast_repo,
    )

    # 2. Chronological train/validation split
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")

    # Sorted, so TimeSeriesSplit folds for threshold tuning are chronological. emp_id breaks
    # ties, so the result does not depend on the row order returned by Feast.
    df = df.sort_values(["event_timestamp", "emp_id"]).reset_index(drop=True)

    train = df[df["event_timestamp"] < cutoff]
    val = df[df["event_timestamp"] >= cutoff]

    X_train = train[feature_names]
    y_train = train[TARGET]

    X_val = val[feature_names]
    y_val = val[TARGET]

    print("Training rows:", len(train))
    print("Validation rows:", len(val))

    # 3. Define candidate models
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            class_weight="balanced",
            importance_type="gain",
            random_state=42,
            n_jobs=2,
            deterministic=True,
            force_row_wise=True,
            verbosity=-1,
        ),
    }

    # 4. Train and evaluate all candidates
    results = []

    for candidate_name, classifier in candidates.items():
        results += train_family(
            candidate_name,
            classifier,
            feature_names,
            X_train,
            y_train,
            X_val,
            y_val,
            cutoff_date,
        )

    # 5. Select best candidate by Business Profit
    best_candidate = select_best(results)

    comparison = pd.DataFrame(
        [
            {
                "model": result["name"],
                "threshold": result["threshold"],
                **result["metrics"],
            }
            for result in results
        ]
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nBest candidate:", best_candidate["name"])

    # 6. Champion Gate
    promote_champion(
        candidate=best_candidate,
        model_name=model_name,
        champion_alias=champion_alias,
        X_val=X_val,
        y_val=y_val,
    )

    print("\nTraining pipeline completed successfully.")


def parse_args() -> argparse.Namespace:

    settings = Settings.from_env()

    parser = argparse.ArgumentParser(description="Train and register employee churn model.")

    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
    )

    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
    )

    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
    )

    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
    )

    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
    )

    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
