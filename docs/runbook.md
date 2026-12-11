# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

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

- **Postgres host port is `5433`.** `POSTGRES_PORT=5433` only changes the host mapping. Inside
  `spark-jupyter` the scripts connect to `postgres:5432`.
- **Audit table timestamp column is `evaluated_at`.** The query in `SANITY_CHECKS.md` uses
  `created_at`, which does not exist. Use:
  ```bash
  docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c \
    "SELECT id, batch_name, dataset_drift_detected, round(max_feature_psi::numeric, 3) AS max_psi, round(enps_missing_ratio::numeric, 3) AS enps_null, evaluated_at FROM drift_runs ORDER BY id;"
  ```
- **`make monitor` scores `T0` first.** It writes `data/predictions_T0_reference.parquet` with the
  current champion, so the reference has `prediction_proba` for the prediction-drift PSI. Re-run
  `make monitor` after every champion change.
- **Feast registry lives in MinIO** (`s3://feast-offline/registry/registry.db`). If
  `feast -c feature_repo feature-views list` is empty, re-run `make build-features` (it applies the
  definitions and materializes Redis). Check the bucket with the MinIO console
  (`http://localhost:9001`).
- **Grafana alerts use `max(...)` across all batches.** While any batch group in Pushgateway has
  drift, the alert keeps firing. To show one batch alone, delete the other group and wait
  ~10–20 s (Prometheus scrape 5 s, rule evaluation 10 s):
  ```bash
  curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
  ```
  Restore it by re-running the `T2_drift` line of `make monitor`. Check rule states with:
  ```bash
  curl -s -u admin:admin http://localhost:3000/api/prometheus/grafana/api/v1/rules
  ```
- **Alert or dashboard changes** in `infra/grafana/provisioning/` are read at start-up only:
  `docker compose restart grafana`.
