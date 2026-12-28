# Předávací prezentace: úkoly pro tým

Soubor: [`handover_presentation.pptx`](handover_presentation.pptx), šablona vyučujícího `mlflow_student_handover_template.pptx`.
Termín odevzdání: **30. 1. 2027 23:59** (šablona; e-mail uvádí 31. 1., platí dřívější).

## Co už je vyplněné

Všechna čísla, která jdou doložit z repa (`docs/architecture.md`, `docs/screenshots/`, kód na `develop`):
KPI karty, stav milníků, manažerské shrnutí, režim datasetu, nastavení Feast a ověření historical/online,
tabulka modelů (4 kandidáti), champion gate a Run ID, top 3 příznaky, výsledky inference T1/T2,
vysvětlení driftu, diagnóza a doporučení, checklist hygieny, stav dokumentace a testů (52 passed),
řádky autorství pro Jana a Filipa.

Zbývá: **13× `[DOPLNIT]`** a **12 rámečků „VLOŽTE SCREENSHOT“**. Najdeš je hledáním (Ctrl+F) `DOPLNIT` a `VLOŽTE`.

## Rozdělení (každý vlastní commit + PR, kvůli slidu 12)

| Kdo | Slidy | Úkol |
|---|---|---|
| **Kateryna Kuznietsova** | 3, 4, 6 | Vložit screenshoty (tabulka níže). Slide 3: doplnit výsledek kontroly duplicit. |
| **Mark Chervets** | 7, 8, 9, 10, 11 | Vložit screenshoty. Slide 7: doplnit „Podíl pred = 1“ pro T1 a T2. |
| **Andrii Pokrovskyi** | 1, 12 | Slide 1: e-maily týmu, finální SHA po merge PR #11. Slide 12: počty commitů všech, screenshot `git shortlog`, 3 ponaučení (domluvit s týmem). Na konci export do PDF. |
| **všichni** | 12 | Doplnit **svůj** řádek: co jsi dělal(a), počet commitů, odkaz na svůj PR. |

Rámeček screenshotu smaž a obrázek dej na jeho místo, ve stejné velikosti.

### Který screenshot kam

| Slide | Rámeček | Soubor v `docs/screenshots/` |
|---|---|---|
| 3 | Ověření dat | `m0_stack/01_compose_and_seed_manifest.png` |
| 4 | MinIO feast-offline | `m1_feature_store/01_minio_feast_offline_bucket.png` (+ `02_minio_feast_registry.png`) |
| 4 | Feast CLI & Redis | `m1_feature_store/03_feast_redis_point_in_time.png` |
| 6 | MLflow UI + @champion | `m2_mlflow/01_compare_runs.png` nebo `02_registered_model_champion.png` (+ `03_model_version_signature.png`) |
| 6 | Feature Importance | `m2_mlflow/04_lightgbm_feature_importance.png` |
| 8 | curl Pushgateway | `m4_drift_monitoring/01_pushgateway_metrics.png` |
| 8 | Postgres drift_runs | `m4_drift_monitoring/02_postgres_drift_runs.png` |
| 9 | Grafana T1_normal | `m4_drift_monitoring/T1_normal/01_grafana_dashboard_T1_normal.png` |
| 9 | Grafana T2_drift | `m4_drift_monitoring/T2_drift/01_grafana_dashboard_T2_drift.png` (+ `02_grafana_alert_rules_firing.png`) |
| 10 | Evidently T2 | `m4_drift_monitoring/T2_drift/05_evidently_daily_hours_T0_vs_T2.png` (+ `06_evidently_enps_missing.png`) |
| 11 | make test + lint / CI | `m5_quality/01_make_test_and_lint.png` (+ zelené GitHub Actions z PR #11) |
| 12 | git shortlog | nový výpis `git shortlog -sn --no-merges main` až po merge (starý `m5_quality/02_...` je bez `.mailmap`) |

### Příkazy pro chybějící hodnoty

Potřebuješ rozjetý stack a data (`docs/runbook.md` §7):

```bash
# Slide 3: duplicity (emp_id, event_timestamp), očekáváno 0
docker compose exec -T spark-jupyter python -c "import pandas as pd; [print(s, pd.read_parquet(f'data/raw_{s}.parquet').duplicated(['emp_id','event_timestamp']).sum()) for s in ['T0_train','T1_prod_normal','T2_prod_drift']]"

# Slide 7: podíl prediction = 1 (po make train + make infer)
docker compose exec -T spark-jupyter python -c "import pandas as pd; [print(b, round(100*pd.read_parquet(f'data/predictions_{b}.parquet').prediction.mean(), 1), '%') for b in ['T1_normal','T2_drift']]"

# Slide 12: počty commitů (s .mailmap, bez merge commitů)
git shortlog -sn --no-merges main
```

## Jak pracovat s .pptx v Gitu (důležité)

`.pptx` je binární soubor a **Git ho neumí sloučit**. Když ho upraví dva lidé zároveň, práce jednoho se ztratí. Proto **štafeta**:

1. **Kateryna** → 2. **Mark** → 3. **Andrii**. Každý napíše do skupiny, až je hotový.
2. Před úpravou vždy: `git checkout develop && git pull`, pak `git checkout -b handover/<jmeno>`.
3. Uprav, ulož, `git add docs/handover/handover_presentation.pptx`, commit, push, PR do `develop`, merge. Teprve pak předej dalšímu.

Před commitem si nastav jméno: `git config --global user.name "Jméno Příjmení"` a `git config --global user.email "<tvůj GitHub e-mail>"`.

## Kontrola před odevzdáním

- [ ] žádné `[DOPLNIT]` ani `VLOŽTE SCREENSHOT` v prezentaci
- [ ] čísla sedí s `docs/architecture.md` (neopisovat jiné týmy, vyučující kontroluje Run ID a `evaluated_at`)
- [ ] na slidu 1 je SHA finálního commitu na `main`
- [ ] export do PDF: `docs/handover/handover_presentation.pdf`
- [ ] tým se shodne, jak na slidu 12 popsat použití AI asistentů (Claude), pokud to pravidla kurzu vyžadují
