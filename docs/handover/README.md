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

## Co zbývá

Prezentaci upravujte v Teams (záložka Soubory, `handover.pptx`), otevře se v prohlížeči.
Každý pak svou verzi nahraje sem na GitHub (postup níže), aby byl příspěvek pod jeho jménem.

| Kdo | Úkol |
|---|---|
| **Filip** (první) | Spustit dva příkazy níže a výsledky napsat do týmového chatu. |
| **Kateryna** | Slide 3: číslo duplicit od Filipa. Slide 12: tři ponaučení z projektu a svůj řádek v tabulce. |
| **Mark** | Slide 7: podíl predikcí od Filipa (T1, T2). Slide 11: screenshot „All checks have passed“ z Pull Requestu #11. Slide 12: svůj řádek. |
| **Andrii** (poslední) | Slide 12: screenshot stránky [Contributors](https://github.com/pavekjan/spark-mlflow-starter/graphs/contributors), počty commitů do tabulky a svůj řádek. Po sloučení do `main`: kód finální verze na slide 1 a export do PDF. |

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

## Jak nahrát prezentaci na GitHub (bez instalace, v prohlížeči)

1. V Teams v prezentaci: **Soubor → Uložit jako → Stáhnout kopii**.
2. Stažený soubor přejmenuj přesně na `handover_presentation.pptx`.
3. Otevři [tuto složku](https://github.com/pavekjan/spark-mlflow-starter/tree/handover/presentation-draft/docs/handover), přihlášený svým účtem.
4. Vpravo nahoře **Add file → Upload files**, přetáhni soubor.
5. Dole napiš, co jsi udělal(a) (např. „Slide 7: podíl predikcí“), a klikni na **Commit changes**.

Pravdou je vždy verze v Teams. Každé nahrání ji jen uloží do historie pod jménem toho, kdo ji nahrál,
takže se nic nepřepíše, i když nahrajete v jiném pořadí.

## Kontrola před odevzdáním

- [ ] žádné `[DOPLNIT]` ani `VLOŽTE SCREENSHOT` v prezentaci (kromě instrukce v patičce slidu 1, ta je ze šablony)
- [ ] čísla sedí s `docs/architecture.md` (neopisovat jiné týmy, vyučující kontroluje Run ID a `evaluated_at`)
- [ ] na slidu 1 je SHA finálního commitu na `main`
- [ ] export do PDF: `docs/handover/handover_presentation.pdf`
- [ ] tým se shodne, jak na slidu 12 popsat použití AI asistentů (Claude), pokud to pravidla kurzu vyžadují
