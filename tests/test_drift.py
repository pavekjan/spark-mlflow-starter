"""Drift verdict module tests: alert rules on plain numbers, config parity, and one
end-to-end run through Evidently."""

from __future__ import annotations

import importlib
import re
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.common import config
from src.common.drift import (
    CRITICAL_HOURS_PSI,
    DATASET_DRIFT_THRESHOLD,
    ENPS_MISSING_THRESHOLD,
    MONITORED_COLUMNS,
    PREDICTION_DRIFT_THRESHOLD,
    DriftMeasurement,
    DriftRun,
    judge_drift,
    measure_drift,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

STABLE = DriftMeasurement(
    feature_psi={c: 0.01 for c in MONITORED_COLUMNS},
    drifted_features_share=0.125,
    prediction_psi=0.08,
    missing_ratios={c: 0.0 for c in MONITORED_COLUMNS},
    daily_hours_mean=5.28,
    mean_predicted_prob=0.036,
)


def with_psi(column: str, value: float) -> DriftMeasurement:
    return replace(STABLE, feature_psi={**STABLE.feature_psi, column: value})


def with_enps_missing(value: float) -> DriftMeasurement:
    return replace(STABLE, missing_ratios={**STABLE.missing_ratios, "enps_score": value})


def test_stable_batch_raises_nothing() -> None:
    verdict = judge_drift(STABLE)
    assert not verdict.dataset_drift_detected
    assert not verdict.data_quality_alert
    assert verdict.reasons == []


@pytest.mark.parametrize(
    ("measurement", "reason"),
    [
        (replace(STABLE, drifted_features_share=DATASET_DRIFT_THRESHOLD), "drifted feature share"),
        (replace(STABLE, prediction_psi=PREDICTION_DRIFT_THRESHOLD), "prediction PSI"),
        (with_psi("daily_hours", CRITICAL_HOURS_PSI), "daily_hours PSI"),
    ],
)
def test_each_drift_rule_alone_fires_at_its_threshold(measurement, reason) -> None:
    verdict = judge_drift(measurement)
    assert verdict.dataset_drift_detected
    assert not verdict.data_quality_alert
    assert len(verdict.reasons) == 1 and verdict.reasons[0].startswith(reason)


def test_drift_rules_stay_quiet_just_below_threshold() -> None:
    below = replace(
        with_psi("daily_hours", CRITICAL_HOURS_PSI - 1e-9),
        drifted_features_share=DATASET_DRIFT_THRESHOLD - 1e-9,
        prediction_psi=PREDICTION_DRIFT_THRESHOLD - 1e-9,
    )
    assert not judge_drift(below).dataset_drift_detected


def test_high_psi_on_other_columns_is_not_critical() -> None:
    assert not judge_drift(with_psi("months_since_promotion", 5.0)).dataset_drift_detected


def test_enps_rule_is_strictly_greater_and_separate_from_drift() -> None:
    at_threshold = judge_drift(with_enps_missing(ENPS_MISSING_THRESHOLD))
    above = judge_drift(with_enps_missing(0.15))
    assert not at_threshold.data_quality_alert
    assert above.data_quality_alert
    assert not above.dataset_drift_detected
    assert above.reasons == ["enps_score missing 15.0% > 5%"]


def test_t2_like_batch_lists_all_reasons() -> None:
    t2 = replace(
        with_psi("daily_hours", 4.41),
        drifted_features_share=0.1875,
        prediction_psi=0.304,
        missing_ratios={**STABLE.missing_ratios, "enps_score": 0.15},
    )
    verdict = judge_drift(t2)
    assert verdict.dataset_drift_detected and verdict.data_quality_alert
    assert [r.split(" ")[0] for r in verdict.reasons] == ["prediction", "daily_hours", "enps_score"]


def test_grafana_enps_alert_uses_the_same_threshold() -> None:
    alerts = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/alerting/drift_alerts.yml").read_text("utf-8")
    )
    rules = [r for g in alerts["groups"] for r in g["rules"]]
    (rule,) = [r for r in rules if r["title"] == "Upstream eNPS Missing Values Spike"]
    (threshold,) = [d["model"] for d in rule["data"] if d["model"].get("type") == "threshold"]
    evaluator = threshold["conditions"][0]["evaluator"]
    assert evaluator["type"] == "gt"
    assert evaluator["params"] == [ENPS_MISSING_THRESHOLD]


def test_drift_run_fields_match_the_drift_runs_table() -> None:
    ddl = (REPO_ROOT / "infra/postgres/init-databases.sql").read_text("utf-8")
    body = re.search(r"CREATE TABLE IF NOT EXISTS drift_runs \((.*?)\);", ddl, re.S).group(1)
    table_columns = [line.split()[0] for line in body.strip().splitlines()]
    assert table_columns[:2] == ["id", "evaluated_at"]  # filled by Postgres
    assert table_columns[2:] == [f.name for f in fields(DriftRun)]


def test_drift_run_insert_statement() -> None:
    run = DriftRun.of("T1_normal", "m", 1, STABLE, judge_drift(STABLE), Path("r.html"))
    sql, values = run.insert_statement()
    assert sql.count("%s") == len(fields(DriftRun)) == len(values)
    assert values[:4] == ("T1_normal", "m", "1", False)
    assert run.max_feature_psi == 0.01


def test_published_metrics_match_the_grafana_contract(monkeypatch) -> None:
    monitor = importlib.import_module("src.04_drift_monitoring")
    pushed = {}
    monkeypatch.setattr(monitor, "push_to_gateway", lambda url, **kw: pushed.update(kw))
    t2 = with_enps_missing(0.15)
    monitor.publish_prometheus(t2, judge_drift(t2), "T2_drift", config.Settings.from_env())

    assert pushed["job"] == "corptech_churn_drift"
    assert pushed["grouping_key"] == {"batch": "T2_drift"}
    value = pushed["registry"].get_sample_value
    assert value(config.METRIC_DATASET_DRIFT_DETECTED) == 0.0
    assert value(config.METRIC_DATASET_DRIFT_SHARE) == 0.125
    assert value(config.METRIC_PREDICTION_DRIFT_SCORE) == 0.08
    assert value(config.METRIC_MEAN_PREDICTED_PROB) == 0.036
    assert value(config.METRIC_MISSING_VALUE_RATIO, {"feature": "enps_score"}) == 0.15
    for column in MONITORED_COLUMNS:
        assert value(config.METRIC_DATA_DRIFT_PSI, {"feature": column}) == 0.01


def test_evidently_measurement_flags_hours_shift_and_enps_nulls(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n = 2000
    categorical = {"department", "seniority_level", "work_mode"}

    def frame(hours_factor: float, enps_null_share: float) -> pd.DataFrame:
        df = pd.DataFrame(
            {c: rng.normal(5.0, 1.0, n) for c in MONITORED_COLUMNS if c not in categorical}
        )
        df["department"] = rng.choice(["Data", "Sales"], n)
        df["seniority_level"] = rng.choice(["Junior", "Senior"], n)
        df["work_mode"] = rng.choice(["Hybrid", "Remote"], n)
        df["daily_hours"] *= hours_factor
        df.loc[: int(n * enps_null_share) - 1, "enps_score"] = np.nan
        df["prediction_proba"] = rng.uniform(0, 0.1, n)
        return df

    reference = frame(1.0, 0.0)
    stable = measure_drift(reference, frame(1.0, 0.0), tmp_path / "t1.html")
    drifted = measure_drift(reference, frame(1.4, 0.15), tmp_path / "t2.html")

    assert set(stable.feature_psi) == set(MONITORED_COLUMNS)
    assert not judge_drift(stable).dataset_drift_detected
    assert stable.missing_ratios["enps_score"] == 0.0
    verdict = judge_drift(drifted)
    assert verdict.dataset_drift_detected and verdict.data_quality_alert
    assert drifted.feature_psi["daily_hours"] >= CRITICAL_HOURS_PSI
    assert drifted.missing_ratios["enps_score"] == pytest.approx(0.15)
    assert (tmp_path / "t2.html").exists()
