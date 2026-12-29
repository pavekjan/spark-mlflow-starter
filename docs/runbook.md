# Operations Runbook

How to start, run, check and repair the local churn MLOps stack. The design and the measured results
are in [`architecture.md`](./architecture.md).

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### 5.1 Operational notes

- **Postgres host port is `POSTGRES_PORT`.** The default in `.env.example` is `5432`. That value
  only changes the host mapping. Inside `spark-jupyter` the scripts connect to `postgres:5432`.
- **`make monitor` and `.\scripts\run.ps1 -Task monitor` score `T0` first.** Both write
  `data/predictions_T0_reference.parquet` with the current champion, so the reference has
  `prediction_proba` for the prediction-drift PSI. Re-run monitor after every champion change.
- **Feast registry lives in MinIO** (`s3://feast-offline/registry/registry.db`). If
  `feast -c feature_repo feature-views list` is empty, re-run `make build-features` (it applies the
  definitions and materializes Redis). Check the bucket with the MinIO console
  (`http://localhost:9001`).
- **Grafana alerts are one instance per `batch`.** The rules use
  `max by (batch) (...)`, so `T1_normal` can stay Normal while `T2_drift` is Firing. Check rule
  states in Grafana: `http://localhost:3000/alerting/list?view=state`.
- **Alert or dashboard changes** in `infra/grafana/provisioning/` are read at start-up only:
  `docker compose restart grafana`.
- **`make train` is safe to repeat.** The same data and code give the same metrics, and the gate
  then keeps the current `@champion`.
- **`drift_runs` is append-only.** Every `make monitor` adds two rows. The Grafana alerts use the
  latest value per batch in Pushgateway, not the history table.

---

## 6. Incident Response: Grafana Alerts

Open the dashboard (`http://localhost:3000`, *CorpTech Churn MLOps*) and read which `batch` fires.
Then get the numbers behind the alert:

```bash
# Audit history: which batch, which model version, when
docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c \
  "SELECT batch_name, model_version, dataset_drift_detected, drifted_features_share, prediction_drift_score, enps_missing_ratio, evaluated_at FROM drift_runs ORDER BY id;"

# Live metrics
curl -fsS http://localhost:9091/metrics | grep mlops_
```

### 6.1 *Upstream eNPS Missing Values Spike* (more than 5% `NULL` in `enps_score`)

1. **Stop using the batch.** Do not send its predictions to HR. The imputer replaced the missing
   scores with the training median, so the output looks valid but is not.
2. **Find the source.** Compare the `NULL` share with the previous batch and contact the owner of the
   survey export. Check the export job and the join on `emp_id`.
3. **Repair and repeat.** Load the corrected file, then run `make infer` and `make monitor`.
4. **Close** when the alert instance of the batch is *Normal* and the new `drift_runs` row shows
   `enps_missing_ratio` at or below `0.05`.

### 6.2 *Dataset Drift Detected*

1. **Read the reason.** `make monitor` prints the rule that fired. The rules are: drifted share ≥ 0.3,
   prediction PSI ≥ 0.2, or `daily_hours` PSI ≥ 1.0. Open `reports/drift_<batch>.html` and sort by
   drift score.
2. **Ignore expected calendar drift.** `tenure_years` and `months_since_promotion` always grow
   between the reference and a later batch.
3. **Decide whether the change is real.** Ask the timesheet owner about `daily_hours`.
   - Data fault (wrong unit, double counting): fix it upstream, then `make infer` and `make monitor`.
   - Real change in work patterns: wait for labels of the new period, add them to the training data
     and run `make train`. The gate decides on the new model.
4. **Never retrain on a batch with an open data-quality alert.**

### 6.3 Rolling back the champion

```bash
docker compose exec -T spark-jupyter python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('corptech_employee_churn', 'champion', '<VERSION>')"
make infer && make monitor
```

`make monitor` scores the `T0` reference again. If a file was scored by another model, monitoring stops
with an error instead of reporting false drift.

### 6.4 Clearing a stale alert

Pushgateway keeps the last pushed values of a batch until they are replaced or deleted. After a fix,
re-run `make monitor`, or delete the old group of one batch:

```bash
curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
```

---

## 7. Clean Re-run from Scratch (reproducing the submitted results)

Use this to reproduce the handover evidence: every number comes from one run of one commit.

```bash
git checkout <final-commit-sha>
docker compose down -v          # removes MLflow DB, MinIO, Postgres, Redis and Grafana volumes
make clean                      # removes generated Parquet files and HTML reports
make up && make ps              # rebuilds the image (DuckDB dependency); minio-init exits 0
make seed-data                  # T0 211,051 rows / T1 20,781 / T2 20,781
make build-features             # Milestone 1
make train                      # Milestone 2: first run registers version 1 as @champion
make train                      # second run: the gate keeps version 1 (tag champion_gate = rejected)
make infer                      # Milestone 3
make monitor                    # Milestone 4: T0 reference, then T1_normal and T2_drift
make test && make lint
```

Feature loading peaks at about 6.5 GB of memory; give Docker Desktop at least 8 GB.

