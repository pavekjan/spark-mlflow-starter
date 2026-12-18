# MLOps Architecture Design Document

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

### 2.1 Rolling windows (`src/common/feature_engineering.py`)

All rolling features are computed in PySpark over
`Window.partitionBy("emp_id").orderBy("event_timestamp")`:

| Feature | Window | Definition |
| :--- | :--- | :--- |
| `avg_daily_hours_7d` | `rowsBetween(-6, 0)` | mean `daily_hours` over the current day + 6 previous days |
| `avg_daily_hours_30d` | `rowsBetween(-29, 0)` | mean `daily_hours` over the current day + 29 previous days |
| `overtime_days_7d` | `rowsBetween(-6, 0)` | number of days with `daily_hours > 9.0` |
| `weekend_work_days_30d` | `rowsBetween(-29, 0)` | sum of `is_weekend_work` |
| `avg_billable_ratio_30d` | `rowsBetween(-29, 0)` | mean `billable_ratio` |

**Why this is leak-free:** the upper frame bound is `0` (`Window.currentRow`), so a feature
for day *t* only uses snapshots with `event_timestamp <= t` and never looks at later rows.
The raw data holds exactly one snapshot per employee per calendar day (weekends filled with
`0 h`), so 7 rows = 7 days and 30 rows = 30 days. During the first days of an employee's
history the window is shorter (partial window, mean over the available days).
`tests/test_feature_engineering.py::test_rolling_features_are_leak_free` proves it: it
overwrites all rows after a cutoff date and asserts that features before the cutoff do not change.

Training (`01_build_features`) and batch inference (`03_batch_inference`) both call one entry
point, `build_features(batch)`, so the features are computed by identical code (no
training/serving skew in the feature logic).

**Known limit:** the windows only see rows of the file being processed. A production batch has
19 days, so its first 29 days of 30-day windows (all of `T1` and `T2`) are partial, while most
training rows have full windows. This lowers the batch probabilities and is part of the `T2`
prediction PSI.

### 2.2 Feast definitions (`feature_repo/features.py`)

- **Entity:** `employee`, `join_keys=["emp_id"]` (`ValueType.STRING`).
- **FileSource:** `path=s3://feast-offline/features/employee_churn_features.parquet`,
  `timestamp_field="event_timestamp"`, `created_timestamp_column="created_timestamp"`,
  `s3_endpoint_override=http://minio:9000`.
- **FeatureView:** `employee_churn_features`, `ttl=365 days`, `online=True`; 18 features
  (3 categorical profile attributes, 10 numeric profile/survey attributes, 5 rolling features).

### 2.3 Point-in-time joins

`store.get_historical_features(entity_df, features)` takes, for each `(emp_id, event_timestamp)`
row of the entity dataframe, the **latest** feature row with
`feature.event_timestamp <= entity.event_timestamp` (and within the TTL); `created_timestamp`
breaks ties. Training (Milestone 2) passes the labelled `T0` spine, so every label is joined
only with features that were known at that moment.

`src/01_build_features.py` verifies this automatically after materialization:
1. **Exact timestamps:** for 2,000 sampled entity rows, the row count is preserved and every
   rolling feature equals the offline value of the same day.
2. **+12 h leakage probe:** entity timestamps are shifted to midday (before the next daily
   snapshot); Feast must still return the same-day values, never the next (future) day.
3. **Online:** `store.get_online_features()` for one employee returns the latest values from Redis.

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Feast registry:** `s3://feast-offline/registry/registry.db`
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`,
  `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

Both model families were explored in `notebooks/sandbox.ipynb` and productionized in
`src/02_train_model.py`. Training features come from `FeatureStore.get_historical_features(...)`
on the labelled `T0` spine. The split is strictly chronological (`--cutoff-date 2026-05-15`):
train = `event_timestamp < 2026-05-15` (158,434 rows), validation = `>= 2026-05-15` (52,617 rows).
Both models use `class_weight="balanced"` and a scikit-learn `Pipeline` with
`SimpleImputer(strategy="median")` for numeric and `most_frequent` + one-hot for categorical columns.
The table shows the first runs with the default threshold `0.5`; version 1 (LightGBM) is the
current champion. Profit-tuned thresholds are in §3.1. Business Profit (EUR) = `TP × 13,000 − FP × 2,000`.

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | TP / FP | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | `0.8584` | `0.1205` | `784 / 11,211` | `−12,230,000` | No |
| LightGBM (Challenger) | `2026-05-15` | `0.7732` | `0.3532` | `291 / 341` | `+3,101,000` | **Yes (version 1)** |

Logistic Regression ranks employees better (higher ROC-AUC), but with balanced class weights it
flags almost 12,000 validation rows. Each false alarm costs €2,000, so its profit is strongly
negative. LightGBM flags far fewer rows with much higher precision, which is what the business
metric rewards. ROC-AUC alone would have picked the wrong model.

- **Promotion Gate Logic:** The best candidate of the current run is chosen by
  `business_profit_eur`. `promote_champion()` then reads the alias
  `corptech_employee_churn@champion` with `MlflowClient().get_model_version_by_alias(...)`
  and the metrics logged on that version's run (`client.get_run(mv.run_id).data.metrics`).
  - If the registered model or the alias does not exist (first run, `RESOURCE_DOES_NOT_EXIST`),
    the candidate is promoted directly.
  - If a champion exists, the candidate is promoted only when its logged `business_profit_eur`
    is higher. When the two profits match (within 0.5 EUR), the higher logged `roc_auc` breaks
    the tie. Otherwise the alias stays where it is. A champion run missing either metric fails
    the training script and does not move the alias.
  - Before promotion the candidate is reloaded from MLflow and re-scored, to prove the logged
    artifact reproduces the metric. Then `mlflow.register_model(...)`, version tags
    (`model_family`, `business_profit_eur`) and
    `MlflowClient().set_registered_model_alias(name, "champion", version)`.
- Every run logs hyperparameters, the feature list (`features.json`), `roc_auc`, `f1`,
  `business_profit_eur`, the confusion-matrix counts, a `feature_importance.png` artifact and a model
  signature from `mlflow.models.infer_signature(...)` (18 inputs, 1 output).

Evidence (`docs/screenshots/m2_mlflow/`):
[run comparison](screenshots/m2_mlflow/01_compare_runs.png) ·
[registered model with `@champion`](screenshots/m2_mlflow/02_registered_model_champion.png) ·
[version 1 signature](screenshots/m2_mlflow/03_model_version_signature.png) ·
[LightGBM feature importance](screenshots/m2_mlflow/04_lightgbm_feature_importance.png).
Milestone 1 evidence: [MinIO `feast-offline` bucket](screenshots/m1_feature_store/01_minio_feast_offline_bucket.png).

### 3.1 Profit-tuned decision threshold

`src/02_train_model.py` tunes the decision threshold for Business Profit instead of using `0.5`:

- `TunedThresholdClassifierCV(pipeline, scoring=make_scorer(business_profit), thresholds=200,
  cv=TimeSeriesSplit(3), refit=True)` searches 200 thresholds with **chronological** folds inside the
  training period only (`< 2026-05-15`, rows sorted by `event_timestamp`). The validation window is
  never used to choose the threshold, so the champion gate still compares on unseen data.
- The refit pipeline is then saved as
  `FixedThresholdClassifier(FrozenEstimator(pipeline), threshold=best)`. The threshold travels inside
  the registered model, so `03_batch_inference.py` stays unchanged (`model.predict()` applies it) and
  does not import any training code.
- Each run logs `decision_threshold` and `cv_business_profit_eur` (mean profit on the CV folds).

| Model | Threshold | CV Profit (train period) | Validation F1 | TP / FP | Validation Profit (EUR) | vs. threshold `0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.980` | `148,229` | `0.0998` | `59 / 107` | `+553,000` | from `−12,230,000` |
| LightGBM | `0.322` | `3,505,638` | `0.2321` | `301 / 1,277` | `+1,359,000` | from `+3,101,000` |

**Result of the champion gate:** the best tuned candidate (LightGBM, `+1,359,000 EUR`) did **not**
beat the current champion (version 1, LightGBM at `0.5`, `+3,101,000 EUR`), so the alias
`@champion` stays on version 1. The gate worked as designed.

**Why the tuned LightGBM threshold is lower than optimal on validation:** the training period
(churn rate `1.42%`) rewards flagging more employees, while the validation period (`1.93%`, other
churners) rewards a stricter threshold. Other leak-free schemes gave the same picture (last 25% of
the training period as a holdout: threshold `0.273`, validation `+1,059,000`; last 35%: `0.294`,
`+1,127,000`). `TimeSeriesSplit(5)` is not usable: its first fold (early January) has no positive
labels. A diagnostic sweep *on* the validation set puts the optimum for LightGBM at `≈0.545`
(`+3,279,000`), very close to `0.5`, so the current champion is already near-optimal. Choosing the
threshold on the validation set would only add a small, optimistically biased gain and would make
the champion comparison unfair, so it is not done.

Evidence: [threshold-tuned runs](screenshots/m2_mlflow/05_compare_runs_profit_threshold.png).

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

`src/03_batch_inference.py` loads only `models:/corptech_employee_churn@champion`, imports nothing from the
training script, computes features with the same `build_features` as training (`rowsBetween(-6, 0)` / `(-29, 0)`) and writes
`data/predictions_T1_normal.parquet` and `data/predictions_T2_drift.parquet` (20,781 rows each).
The reference for monitoring is `T0` scored by the same champion
(`data/predictions_T0_reference.parquet`), so `prediction_proba` can be compared with PSI.

`src/04_drift_monitoring.py` orchestrates one monitoring run with the Drift verdict module
`src/common/drift.py`:

1. `measure_drift` runs Evidently 0.7 (`DataDriftPreset(method="psi")` on the 16 raw input
   columns, `ValueDrift("prediction_proba", method="psi")`, `MissingValueCount("enps_score")`),
   saves the HTML report and returns a plain `DriftMeasurement`.
2. `judge_drift` applies the alert rules below to those numbers. It is pure (no I/O), so every
   rule and threshold is unit-tested with plain numbers. It returns a `DriftVerdict` with the rules
   that fired, which the run prints under the status.
3. The run pushes the metrics to Pushgateway (`job="corptech_churn_drift"`,
   `grouping_key={"batch": ...}`) and inserts one `DriftRun` row into `mlops_monitoring.drift_runs`.
   A test keeps the `DriftRun` fields equal to the table columns in `init-databases.sql`.

**Thresholds:** a column drifts when PSI ≥ `0.1`. `dataset_drift_detected = 1` when the drifted share
≥ `0.3`, **or** prediction PSI ≥ `0.2`, **or** `daily_hours` PSI ≥ `1.0` (critical business feature).
Grafana alerts: *Dataset Drift Detected* (`mlops_dataset_drift_detected > 0`) and
*Upstream eNPS Missing Values Spike* (`enps_score` missing ratio > `5%`). The verdict reports the
same eNPS rule as `data_quality_alert`, and a test keeps the Grafana threshold equal to the Python
constant.

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | `false` (**STABLE**) | `0.125` (2 / 16) | `0.0802` | `0.0%` | `5.28` | `0.0363` |
| `T2_drift` | `true` (**DRIFT ALERT**) | `0.1875` (3 / 16) | `0.3042` | `15.0%` (3,117 NULLs) | `7.40` | `0.0325` |

Key per-feature PSI values (vs `T0`):

| Feature | `T1_normal` | `T2_drift` |
| :--- | :---: | :---: |
| `daily_hours` | `0.0043` | **`4.4115`** |
| `months_since_promotion` | `0.7051` | `0.7051` |
| `tenure_years` | `0.2331` | `0.2331` |
| `enps_score` | `0.0099` | `0.0109` |
| all other columns | `< 0.013` | `< 0.013` |

### 4.1 Diagnosis

1. **`T1_normal` is healthy.** The only two drifted columns are `months_since_promotion` and
   `tenure_years`. Both grow with the calendar date, so a July batch always has larger values than
   the January–June reference. This is expected time drift, not a data fault, and it stays below the
   dataset-drift share (`0.125 < 0.3`). Prediction PSI is low (`0.08`) and no alert fires.
2. **`T2_drift` has two independent root causes:**
   - **Covariate shift in `daily_hours` (+40%).** The mean rises from `5.28 h` to `7.40 h`
     (`1.40×`), PSI `4.41`. This changes the rolling features (`avg_daily_hours_7d/30d`,
     `overtime_days_7d`) and moves the prediction distribution (prediction PSI `0.30`).
   - **Upstream data-quality bug in `enps_score`.** 15% of rows (3,117) arrive as `NULL`, while
     `T0` and `T1` have 0%. Its PSI still stays low (`0.011`), so drift metrics alone would hide
     this bug. The separate missing-value metric and the
     *Upstream eNPS Missing Values Spike* alert catch it.
3. **Why batch inference does not crash on `T2`, yet the output is wrong.** The model pipeline
   contains `SimpleImputer(strategy="median")`, so `NULL` eNPS values are silently replaced by the
   training median. Unseen high `daily_hours` values are valid floats, so the model scores them
   without error. The job succeeds, but predictions shift (mean probability drops from `0.0363` to
   `0.0325`). `enps_score` is the model's most important feature, so imputing 15% of it removes the
   strongest churn signal for those employees. This is silent degradation, and only monitoring of
   input and prediction distributions shows it, because the 30-day churn label arrives too late.

### 4.2 Remediation

- **Fix the upstream eNPS pipeline first** (survey export / join). Add a data-quality gate before
  scoring: if `enps_score` NULL share > 5%, block or quarantine the batch and page the data owner,
  instead of letting the imputer hide the gap.
- **Validate the `daily_hours` change** with the timesheet owners. If it is a unit or ingestion bug
  (for example double-counted entries), fix it upstream and re-score. If it is a real change in
  working patterns, collect labels for the new period and **retrain**, then let the champion gate
  decide on the new model.
- Do not retrain on corrupted data: retraining on `T2` as is would teach the model the NULL/median
  artefact.
- Keep the time-driven features (`tenure_years`, `months_since_promotion`) monitored, but consider a
  rolling reference window so natural calendar growth does not raise false drift.

### Grafana Dashboard Screenshots

Screenshots are saved per milestone and per batch under `docs/screenshots/`.

- **Healthy Batch (`T1_normal`)** — status **STABLE**, 0 alerts firing (`docs/screenshots/m4_drift_monitoring/T1_normal/`):
  [dashboard](screenshots/m4_drift_monitoring/T1_normal/01_grafana_dashboard_T1_normal.png) ·
  [alert rules: 2 Normal](screenshots/m4_drift_monitoring/T1_normal/02_grafana_alert_rules_normal.png) ·
  [feature PSI panel](screenshots/m4_drift_monitoring/T1_normal/03_grafana_feature_psi_panel.png) ·
  [Evidently report](screenshots/m4_drift_monitoring/T1_normal/04_evidently_report_T1_normal.png)
- **Drift & DQ Alert (`T2_drift`)** — **DRIFT ALERT**, *Dataset Drift Detected* and *Upstream eNPS
  Missing Values Spike* **FIRING** (`docs/screenshots/m4_drift_monitoring/T2_drift/`):
  [dashboard](screenshots/m4_drift_monitoring/T2_drift/01_grafana_dashboard_T2_drift.png) ·
  [alert rules: 2 Firing](screenshots/m4_drift_monitoring/T2_drift/02_grafana_alert_rules_firing.png) ·
  [feature PSI panel](screenshots/m4_drift_monitoring/T2_drift/03_grafana_feature_psi_panel.png) ·
  [Evidently report](screenshots/m4_drift_monitoring/T2_drift/04_evidently_report_T2_drift.png)

  Note: the Evidently headline for `T2_drift` says *Dataset Drift is NOT detected*, because only the
  share rule is shown there (`0.188 < 0.3`). Our `dataset_drift_detected` flag also fires on
  prediction PSI (`0.30 ≥ 0.2`) and `daily_hours` PSI (`4.41 ≥ 1.0`), which is why Grafana shows
  **DRIFT ALERT**.

> Both Grafana alert rules use `max(...)` over all batches in Pushgateway. To capture the
> `T1_normal` state alone, the `batch=T2_drift` group was deleted from Pushgateway
> (`curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift`), the
> alerts returned to Normal, and `T2_drift` was then re-pushed by re-running its monitoring command.
