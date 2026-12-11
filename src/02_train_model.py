"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

Pipeline:
1. Load the labelled entity spine ``(emp_id, event_timestamp, churned_within_30d)`` from T0.
2. Pull point-in-time-correct features with ``FeatureStore.get_historical_features(...)``.
3. Strict chronological split at ``--cutoff-date`` (train < cutoff <= validation).
4. Train two model families (Logistic Regression baseline vs. LightGBM) in scikit-learn
   ``Pipeline``s with imputation, so NULLs in production (T2 ``enps_score``) do not crash.
5. Tune the decision threshold for Business Profit WITHOUT touching validation data:
   fit on train minus its last 30 days, pick the profit-maximizing threshold on those
   30 days, then refit on the full training window.
6. Log params, ``roc_auc`` / ``f1`` / ``business_profit_eur``, a feature-importance PNG and
   the model signature to MLflow.
7. Champion gate: re-score the current ``models:/<name>@champion`` on the same validation
   window; register the best challenger and move ``@champion`` only if it earns more.
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.frozen import FrozenEstimator  # noqa: E402
from sklearn.model_selection import FixedThresholdClassifier  # noqa: E402

from src.common.config import Settings  # noqa: E402
from src.common.feature_engineering import FEATURE_COLUMNS, TIMESTAMP_COL  # noqa: E402
from src.common.training import (  # noqa: E402
    INTERVENTION_COST_EUR,
    MODEL_FAMILIES,
    RETENTION_SAVINGS_EUR,
    best_profit_threshold,
    build_pipeline,
    default_params,
    evaluate,
    feature_importance,
    features_and_target,
    fetch_training_frame,
    load_entity_spine,
    temporal_split,
)

THRESHOLD_TUNING_DAYS = 30


def train_candidate(model_family: str, split, X_train, y_train, X_valid) -> dict:
    """Tune threshold on the tail of the training window, refit on all of it, score valid."""
    params = default_params(model_family, y_train)

    # --- threshold tuning on the last 30 days of TRAIN (validation stays untouched) ---
    tune_cutoff = split.cutoff - timedelta(days=THRESHOLD_TUNING_DAYS)
    inner = (split.train[TIMESTAMP_COL] < tune_cutoff).to_numpy()
    threshold, tuning_profit = 0.5, float("nan")
    if y_train[inner].sum() > 0 and y_train[~inner].sum() > 0:
        tuner = build_pipeline(model_family, default_params(model_family, y_train[inner]))
        tuner.fit(X_train[inner], y_train[inner])
        tail_proba = tuner.predict_proba(X_train[~inner])[:, 1]
        threshold, tuning_profit = best_profit_threshold(y_train[~inner], tail_proba)

    # --- final fit on the full training window, wrapped with the tuned threshold ---
    pipeline = build_pipeline(model_family, params)
    pipeline.fit(X_train, y_train)
    model = FixedThresholdClassifier(
        FrozenEstimator(pipeline), threshold=threshold, response_method="predict_proba"
    ).fit(X_train, y_train)

    proba = model.predict_proba(X_valid)[:, 1]
    return {
        "family": model_family,
        "params": params,
        "pipeline": pipeline,
        "model": model,
        "threshold": threshold,
        "tuning_profit": tuning_profit,
        "valid_proba": proba,
    }


def skops_types_of(model) -> list[str]:
    """Types skops does not trust by default that appear in our own freshly trained model."""
    import skops.io

    return sorted(skops.io.get_untrusted_types(data=skops.io.dumps(model)))


def importance_figure(pipeline, title: str):
    importance = feature_importance(pipeline).head(20)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importance.index, importance.values, color="#3b6ea5")
    ax.set_title(title)
    ax.set_xlabel("importance")
    fig.tight_layout()
    return fig, importance


def log_candidate(cand: dict, split, X_valid, y_valid, cutoff_date: str) -> dict:
    """Log one candidate as an MLflow run; returns metrics + model info."""
    metrics = evaluate(y_valid, cand["valid_proba"], cand["threshold"])
    with mlflow.start_run(run_name=cand["family"]) as run:
        mlflow.set_tags({"model_family": cand["family"], "milestone": "2", "split": "temporal"})
        mlflow.log_params(
            {
                "model_family": cand["family"],
                "cutoff_date": cutoff_date,
                "train_rows": len(split.train),
                "valid_rows": len(split.valid),
                "train_end": str(split.train[TIMESTAMP_COL].max().date()),
                "valid_start": str(split.valid[TIMESTAMP_COL].min().date()),
                "n_features": len(FEATURE_COLUMNS),
                "threshold_tuning_window_days": THRESHOLD_TUNING_DAYS,
                "retention_savings_eur": RETENTION_SAVINGS_EUR,
                "intervention_cost_eur": INTERVENTION_COST_EUR,
                **{f"clf__{k}": v for k, v in cand["params"].items()},
            }
        )
        mlflow.log_dict({"features": FEATURE_COLUMNS}, "feature_list.json")
        mlflow.log_metrics(metrics)
        if not np.isnan(cand["tuning_profit"]):
            mlflow.log_metric("threshold_tuning_profit_eur", cand["tuning_profit"])

        fig, importance = importance_figure(
            cand["pipeline"], f"Feature importance - {cand['family']}"
        )
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)
        mlflow.log_dict(importance.round(6).to_dict(), "feature_importance.json")

        example = X_valid.head(200)
        signature = infer_signature(example, cand["model"].predict(example))
        model_info = mlflow.sklearn.log_model(
            sk_model=cand["model"],
            name="model",
            signature=signature,
            input_example=X_valid.head(5),
            # MLflow 3 persists sklearn models with skops (no arbitrary pickle code); declare
            # the library types used by THIS model (numpy dtypes, LightGBM classes) as trusted.
            skops_trusted_types=skops_types_of(cand["model"]),
        )
    return {**cand, "metrics": metrics, "run_id": run.info.run_id, "model_info": model_info}


def score_champion(model_name: str, alias: str, X_valid, y_valid, client: MlflowClient):
    """Re-evaluate the current champion on today's validation window (None if absent)."""
    try:
        version = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None
    try:
        champion = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
        proba = champion.predict_proba(X_valid)[:, 1]
        threshold = float(getattr(champion, "threshold", 0.5))
        metrics = evaluate(y_valid, proba, threshold)
        source = "re-scored on current validation window"
    except Exception as exc:  # e.g. schema changed between versions -> fall back to logs
        stored = client.get_run(version.run_id).data.metrics
        metrics = {k: stored.get(k, float("-inf")) for k in ("business_profit_eur", "roc_auc")}
        source = f"stored run metrics ({type(exc).__name__} while re-scoring)"
    return {"version": version.version, "metrics": metrics, "source": source}


def is_better(challenger: dict, champion: dict) -> bool:
    """Primary metric: business profit; tie-break: ROC-AUC."""
    ch, cp = challenger["metrics"], champion["metrics"]
    if ch["business_profit_eur"] != cp["business_profit_eur"]:
        return ch["business_profit_eur"] > cp["business_profit_eur"]
    return ch["roc_auc"] > cp.get("roc_auc", float("-inf"))


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> dict:
    """Train model using Feast historical features and promote @champion in MLflow."""
    from feast import FeatureStore

    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    # 1-2. Labelled spine + point-in-time features from Feast
    spine = load_entity_spine(entity_input)
    print(f"[data] entity spine: {len(spine):,} rows from {entity_input}")
    store = FeatureStore(repo_path=str(feast_repo))
    frame = fetch_training_frame(store, spine)

    # 3. Strict temporal split
    split = temporal_split(frame, cutoff_date)
    print(f"[split] cutoff {cutoff_date}\n{split.describe()}")
    X_train, y_train = features_and_target(split.train)
    X_valid, y_valid = features_and_target(split.valid)

    # 4-6. Train, evaluate and log every model family
    results = []
    for family in MODEL_FAMILIES:
        print(f"[train] {family} ...")
        cand = train_candidate(family, split, X_train, y_train, X_valid)
        logged = log_candidate(cand, split, X_valid, y_valid, cutoff_date)
        m = logged["metrics"]
        print(
            f"  roc_auc={m['roc_auc']:.4f} f1={m['f1']:.4f} "
            f"profit=EUR {m['business_profit_eur']:,.0f} (threshold={m['decision_threshold']:.2f}, "
            f"TP={m['tp']:.0f} FP={m['fp']:.0f})  run_id={logged['run_id']}"
        )
        results.append(logged)

    best = max(
        results, key=lambda r: (r["metrics"]["business_profit_eur"], r["metrics"]["roc_auc"])
    )
    print(f"[select] best challenger: {best['family']}")

    # 7. Champion gate
    champion = score_champion(model_name, champion_alias, X_valid, y_valid, client)
    if champion is None:
        promote, reason = True, "no existing champion"
    elif is_better(best, champion):
        promote = True
        reason = (
            f"challenger EUR {best['metrics']['business_profit_eur']:,.0f} > champion v"
            f"{champion['version']} EUR {champion['metrics']['business_profit_eur']:,.0f} "
            f"({champion['source']})"
        )
    else:
        promote = False
        reason = (
            f"champion v{champion['version']} EUR {champion['metrics']['business_profit_eur']:,.0f}"
            f" >= challenger EUR {best['metrics']['business_profit_eur']:,.0f} "
            f"({champion['source']})"
        )

    for r in results:
        client.set_tag(r["run_id"], "promoted_to_champion", str(promote and r is best).lower())
    client.set_tag(best["run_id"], "champion_gate_reason", reason)

    new_version = None
    if promote:
        registered = mlflow.register_model(best["model_info"].model_uri, model_name)
        new_version = registered.version
        client.set_registered_model_alias(model_name, champion_alias, new_version)
        client.set_model_version_tag(model_name, new_version, "model_family", best["family"])
        client.set_model_version_tag(
            model_name,
            new_version,
            "business_profit_eur",
            str(best["metrics"]["business_profit_eur"]),
        )
        client.set_model_version_tag(
            model_name, new_version, "decision_threshold", str(best["threshold"])
        )
        print(f"[gate] PROMOTED {model_name} v{new_version} -> @{champion_alias}: {reason}")
    else:
        print(f"[gate] kept current @{champion_alias}: {reason}")

    summary = {
        "models": {
            r["family"]: {k: r["metrics"][k] for k in ("roc_auc", "f1", "business_profit_eur")}
            | {"threshold": r["threshold"], "run_id": r["run_id"]}
            for r in results
        },
        "best": best["family"],
        "promoted": promote,
        "registered_version": new_version,
        "reason": reason,
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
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
