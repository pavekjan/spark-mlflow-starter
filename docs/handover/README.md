# Předávací prezentace: úkoly pro tým

Soubor: [`handover_presentation.pptx`](handover_presentation.pptx), šablona vyučujícího `mlflow_student_handover_template.pptx`.
Termín odevzdání: **30. 1. 2027 23:59** (šablona; e-mail uvádí 31. 1., platí dřívější).

## Co už je hotové

- **Všechna čísla**, která jdou doložit z repa (`docs/architecture.md`, kód na `develop`): KPI karty, stav milníků,
  shrnutí, data, Feast, tabulka 4 kandidátů, champion gate a Run ID, top 3 příznaky, výsledky T1/T2,
  drift, diagnóza, checklist, dokumentace a testy (52 passed), řádky autorství Jana a Filipa.
- **11 z 12 screenshotů** z Filipova finálního běhu 28. 12. (`docs/screenshots/`): stack + seed manifest,
  MinIO (parquet + `registry.db`), Feast/Redis, MLflow (4 běhy s Run ID + `@champion` + signature),
  feature importance, Pushgateway, Postgres `drift_runs`, Grafana T1 (STABLE, 1 řádek, alerty Normal)
  a T2 (DRIFT ALERT, 2 řádky, alerty Firing), Evidently T2, `make test` + `make lint`.

## Co zbývá (každý vlastní commit + PR, kvůli slidu 12)

Hledej v prezentaci (Ctrl+F) `DOPLNIT` a `VLOŽTE`.

| Kdo | Slide | Úkol |
|---|---|---|
| **Kateryna Kuznietsova** | 3 | Výsledek kontroly duplicit (příkaz níže), očekáváno 0. |
| | 12 | Návrh **3 technických ponaučení** (prodiskutovat s týmem). |
| **Mark Chervets** | 7 | „Podíl pred = 1“ pro T1 a T2 (příkaz níže). |
| | 11 | Přidat screenshot zelených **GitHub Actions** (záložka Checks v PR #11) vedle výstupu testů. |
| **Andrii Pokrovskyi** | 1 | Po merge PR #11 tag na `main` (např. `v1.0-final`) a jeho SHA/tag do rámečku. |
| | 12 | Počty commitů všech (`git shortlog`), screenshot `git shortlog` místo rámečku, na konci export do **PDF**. |
| **všichni** | 12 | Doplnit **svůj** řádek: co jsi dělal(a), odkaz na svůj PR. |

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

- [ ] žádné `[DOPLNIT]` ani `VLOŽTE SCREENSHOT` v prezentaci (kromě instrukce v patičce slidu 1, ta je ze šablony)
- [ ] čísla sedí s `docs/architecture.md` (neopisovat jiné týmy, vyučující kontroluje Run ID a `evaluated_at`)
- [ ] na slidu 1 je SHA finálního commitu na `main`
- [ ] export do PDF: `docs/handover/handover_presentation.pdf`
- [ ] tým se shodne, jak na slidu 12 popsat použití AI asistentů (Claude), pokud to pravidla kurzu vyžadují
