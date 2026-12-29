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

**Known limit:** the windows only see rows of the file being processed, because Milestone 3 asks
for features computed on the incoming batch. A production batch has 19 days, so the 30-day windows
in `T1` and `T2` are always partial, while most training rows have full windows. We measured the
effect in a separate offline check with the same model: when the batch windows also get the
earlier history, the `T2` prediction PSI falls from `0.30` to `0.07`. So the prediction-drift
signal on `T2` is fragile (see also the note in §4 on empty PSI bins). The `daily_hours` and eNPS signals are not:
they are measured on raw columns. The next step in production would be to pass the last 29 days of
history to `build_features` and keep only the new rows.

### 2.2 Feast definitions (`feature_repo/features.py`)

- **Entity:** `employee`, `join_keys=["emp_id"]` (`ValueType.STRING`).
- **FileSource:** `path=s3://feast-offline/features/employee_churn_features.parquet`,
  `timestamp_field="event_timestamp"`, `created_timestamp_column="created_timestamp"`,
  `s3_endpoint_override=http://minio:9000`.
- **Offline engine:** DuckDB (`offline_store.type: duckdb`). It joins by time directly, while the
  Dask engine (`type: file`) first joins all days of an employee. Open the store with
  `open_feature_store` (`src/common/feature_store.py`), which connects DuckDB to MinIO.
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

Both model families were explored in `notebooks/sandbox.ipynb` and moved to
`src/02_train_model.py`. Training features come from `FeatureStore.get_historical_features(...)`
on the labelled `T0` spine (211,051 rows in, 211,051 rows out). The split is strictly chronological
(`--cutoff-date 2026-05-15`): train = `event_timestamp < 2026-05-15` (158,434 rows, churn 1.42%),
validation = `>= 2026-05-15` (52,617 rows, churn 1.93%). Both models use `class_weight="balanced"`
and a scikit-learn `Pipeline` with `SimpleImputer(strategy="median")` for numeric and
`most_frequent` + one-hot for categorical columns.

One training run logs **four candidates**: two model families, each with two decision thresholds.
The `default` threshold is `0.5`. The `profit_tuned` threshold is described in §3.1.
Business Profit (EUR) = `TP × 13,000 − FP × 2,000`.

| MLflow run | Run ID | Threshold | CV profit (train period) | ROC-AUC | F1 | TP / FP | Validation profit (EUR) | `@champion` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (default) | `772dc063` | `0.500` | `−5,129,983` | `0.8584` | `0.1205` | `784 / 11,211` | `−12,230,000` | No |
| Logistic Regression (profit_tuned) | `91faca7e` | `0.980` | `148,883` | `0.8584` | `0.0998` | `59 / 107` | `+553,000` | No |
| **LightGBM (default)** | `e3759208` | `0.500` | `3,486,495` | `0.7732` | `0.3532` | `291 / 341` | **`+3,101,000`** | **Yes (version 1)** |
| LightGBM (profit_tuned) | `6c030a75` | `0.332` | `3,582,709` | `0.7732` | `0.2360` | `301 / 1,234` | `+1,445,000` | No |

Logistic Regression ranks employees better (higher ROC-AUC), but with balanced class weights and
threshold `0.5` it flags almost 12,000 validation rows. Each false alarm costs €2,000, so its profit
is strongly negative. LightGBM flags 632 rows and 46% of them really leave, which is what the
business metric rewards. ROC-AUC alone would have picked the wrong model.

- **Promotion gate:** the best candidate of the run is chosen by `business_profit_eur`.
  `promote_champion()` then reads the alias `corptech_employee_churn@champion` with
  `MlflowClient().get_model_version_by_alias(...)` and the metrics logged on that version's run.
  - If the registered model or the alias does not exist (first run, `RESOURCE_DOES_NOT_EXIST`),
    the candidate is promoted directly.
  - If a champion exists, the candidate is promoted only when its logged profit is higher.
    When the two profits match (within 0.5 EUR), the higher logged `roc_auc` decides. Equal profit
    and equal ROC-AUC keep the champion. The tie rule is our own addition to the assignment.
  - A champion run that misses either metric fails the training script and does not move the alias.
  - Before promotion the candidate is reloaded from MLflow and re-scored, to prove that the logged
    artifact reproduces the metric. Only then is the version registered and the alias set.
- **The gate leaves a trace.** The candidate run gets the tag `champion_gate`. The first run
  (17:35) has `promoted: v1`. We then ran `make train` again on the same data. It produced the same
  metrics, so the gate kept version 1 and the new run (`a10fe553`) has `rejected: v1 stays`.
- Every run logs hyperparameters, the feature list (`features.json`), `roc_auc`, `f1`,
  `business_profit_eur`, the confusion-matrix counts, a `feature_importance.png` artifact and a model
  signature from `mlflow.models.infer_signature(...)` (18 inputs, 1 output).

Evidence (`docs/screenshots/m2_mlflow/`):
[comparison of the four runs](screenshots/m2_mlflow/01_compare_runs.png) ·
[registered model with `@champion`](screenshots/m2_mlflow/02_registered_model_champion.png) ·
[version 1 signature](screenshots/m2_mlflow/03_model_version_signature.png) ·
[LightGBM feature importance](screenshots/m2_mlflow/04_lightgbm_feature_importance.png) ·
[second run rejected by the gate](screenshots/m2_mlflow/05_second_run_gate_rejected.png) ·
[champion run](screenshots/m2_mlflow/06_champion_run.png).

Milestone 1 evidence (`docs/screenshots/m1_feature_store/`):
[MinIO feature table](screenshots/m1_feature_store/01_minio_feast_offline_bucket.png) ·
[MinIO Feast registry](screenshots/m1_feature_store/02_minio_feast_registry.png) ·
[Feast, Redis and a point-in-time join](screenshots/m1_feature_store/03_feast_redis_point_in_time.png).
Stack evidence: [containers and seed manifest](screenshots/m0_stack/01_compose_and_seed_manifest.png).

### 3.1 Profit-tuned decision threshold

- `TunedThresholdClassifierCV(pipeline, scoring=make_scorer(business_profit), thresholds=200,
  cv=TimeSeriesSplit(3), refit=True)` searches 200 thresholds with **chronological** folds inside the
  training period only (`< 2026-05-15`). The validation window is never used to set a threshold.
- Each family is fitted once. Both candidates of a family share the same fitted pipeline and differ
  only in the threshold, so they have the same ROC-AUC.
- The candidate is saved as `FixedThresholdClassifier(FrozenEstimator(pipeline), threshold=...)`. The
  threshold travels inside the registered model, so `03_batch_inference.py` only calls
  `model.predict()` and imports no training code.

**Result.** Tuning rescues Logistic Regression (from `−12,230,000` to `+553,000` EUR), but it does not
help LightGBM. For LightGBM the training folds slightly prefer the lower threshold `0.332`
(`3,582,709` against `3,486,495` EUR, a gap of 3%). On the later validation period that threshold
adds only 10 true positives and 893 false alarms, so the profit falls to `+1,445,000` EUR.

**What this number is and is not.** The gate picks the best of four candidates on the validation
window, so `+3,101,000` EUR is a slightly optimistic estimate. We also screened
several class-weight and regularisation settings and kept the current ones, because they had the best
cross-validated profit in the training period, although another setting scored higher on validation.
A fully unbiased estimate needs labels from a
period that no model decision has used, for example `T1` once its 30-day churn window has closed.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

`src/03_batch_inference.py` loads only `models:/corptech_employee_churn@champion`, imports nothing from the
training script (a test checks this), computes features with the same `build_features` as training (`rowsBetween(-6, 0)` / `(-29, 0)`) and writes
`data/predictions_T1_normal.parquet` and `data/predictions_T2_drift.parquet` (20,781 rows each).
The reference for monitoring is `T0` scored by the same champion
(`data/predictions_T0_reference.parquet`), so `prediction_proba` can be compared with PSI. Every
scored file carries the column `model_run_id`. Monitoring stops with an error when the reference or
the batch was scored by a run other than the current champion, because PSI between two different
models would look like drift.

Before scoring, the script prints a warning for every model feature with more than 5% missing values
(the same threshold as the eNPS alert). The batch is still scored; the warning only makes the gap
visible before the imputer fills it.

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
≥ `0.3`, **or** prediction PSI ≥ `0.2`, **or** `daily_hours` PSI ≥ `1.0`. The last rule is our own
addition: `daily_hours` is the critical business input, and one badly shifted column out of 16 can
never reach the share rule alone.
Grafana alerts are one instance per `batch`: *Dataset Drift Detected*
(`max by (batch) (mlops_dataset_drift_detected) > 0`) and
*Upstream eNPS Missing Values Spike*
(`max by (batch) (mlops_missing_value_ratio{feature="enps_score"}) > 0.05`). The verdict reports the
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
     `overtime_days_7d`) and moves the prediction distribution (prediction PSI `0.30`, but
     see the note on empty PSI bins below).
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

Screenshots are saved per milestone and per batch under `docs/screenshots/`. All come from one
pipeline run on 2026-12-28. Both metric sinks after that run:
[Pushgateway metrics](screenshots/m4_drift_monitoring/01_pushgateway_metrics.png) ·
[Postgres `drift_runs`](screenshots/m4_drift_monitoring/02_postgres_drift_runs.png)
(`T1_normal` evaluated at 16:37:50 UTC, `T2_drift` at 16:39:53 UTC).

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
  [Evidently report](screenshots/m4_drift_monitoring/T2_drift/04_evidently_report_T2_drift.png),
  [`daily_hours` T0 vs T2](screenshots/m4_drift_monitoring/T2_drift/05_evidently_daily_hours_T0_vs_T2.png),
  [`enps_score` missing values](screenshots/m4_drift_monitoring/T2_drift/06_evidently_enps_missing.png)

  Note: the Evidently headline for `T2_drift` says *Dataset Drift is NOT detected*, because only the
  share rule is shown there (`0.1875 < 0.3`). Our `dataset_drift_detected` flag also fires on
  prediction PSI (`0.30 ≥ 0.2`) and `daily_hours` PSI (`4.41 ≥ 1.0`), which is why Grafana shows
  **DRIFT ALERT** on the `T2_drift` alert instance. The `T1_normal` instance stays Normal.

  Note on empty PSI bins: treat the prediction PSI as a weak signal. The model gives no score above
  `0.81` in either batch, while 1.5% of `T0` rows score above `0.84`, so the top three bins are
  empty in both `T1` and `T2`. Evidently 0.7.23 replaces an empty bin with `0.0001`, but when the
  smallest non-empty bin holds `0.0001` or less it uses that share divided by 10^6. This happens
  only for `T2` (smallest bin `0.000096`). With `0.0001` in both batches the prediction PSI is
  `0.08` for `T1` and `0.09` for `T2`, below the `0.2` limit. The alert is still correct without
  it: `daily_hours` PSI (`4.41 ≥ 1.0`) fires the same flag alone.

---

## 5. Deviations from the Assignment Specification

The instructor files `docs/STUDENT_ASSIGNMENT.md` and `docs/SANITY_CHECKS.md` are kept unchanged.
Where our implementation intentionally differs from them, the difference and the reason are listed here.

| Area | Specification | Our implementation | Reason |
| :--- | :--- | :--- | :--- |
| Feast entity name | `emp_id` entity | Entity `employee` with `join_keys=["emp_id"]` (`feast entities list` prints `employee`) | The entity names the business object; the join key is still `emp_id`, so joins and lookups are unchanged. |
| Feast offline engine | file offline store (Dask) | `offline_store.type: duckdb` with the same `FileSource` on MinIO (`src/common/feature_store.py`) | Dask joined every day of an employee before filtering by time (~37M intermediate rows); DuckDB joins by time directly. Same point-in-time result, training 83.6 s → 23.7 s. |
| Candidates & threshold | ≥ 2 model families | 2 families × 2 thresholds (`0.5` and profit-tuned on chronological folds of the training period), §3–3.1 | Business profit depends on the threshold; the tuned threshold never sees the validation window. |
| Champion gate | promote only if the challenger outperforms | Compares the **logged** `business_profit_eur`; within `0.5` EUR it is a tie and the higher `roc_auc` decides | Deterministic, auditable rule; the candidate is re-scored before registration. |
| Monitoring reference | `data/raw_T0_train.parquet` | `data/predictions_T0_reference.parquet` — `T0` scored by the current champion (`make monitor` runs `03_batch_inference.py` on `T0` first) | The raw `T0` has no `prediction_proba`, so prediction-drift PSI could not be computed against it. |
| Dataset drift rule | drifted share `>= 0.3` OR prediction PSI `>= 0.2` | Same two rules **plus** `daily_hours` PSI `>= 1.0` (`CRITICAL_HOURS_PSI` in `src/common/drift.py`) | `daily_hours` drives three model features. On our data `T2_drift` already fires through the prediction-PSI rule, so the verdict is the same either way. |
| Grafana alert queries | `max(mlops_dataset_drift_detected)`, `max(mlops_missing_value_ratio{feature="enps_score"})` | `max by (batch) (...)` in `infra/grafana/provisioning/alerting/drift_alerts.yml` | One alert instance per batch: `T1_normal` stays Normal while `T2_drift` is Firing, even after both batches were pushed. |
| Postgres check query | `SANITY_CHECKS.md` selects `created_at` | The `drift_runs` column is `evaluated_at` (`infra/postgres/init-databases.sql`) | The documented query fails as written; we use `evaluated_at`, as the handover template does. |

