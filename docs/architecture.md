# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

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

The same function is shared with batch inference (Milestone 3), so training and serving
features are computed by identical code (no training/serving skew).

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

<!-- TODO: Summarize your model comparison from `notebooks/sandbox.ipynb` and your automated promotion rule in `src/02_train_model.py`. -->

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| LightGBM (Challenger) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

- **Promotion Gate Logic:** <!-- TODO: Describe which metric decides promotion and how MlflowClient handles missing initial @champion -->

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
