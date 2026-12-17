# Glossary

Domain terms for the CorpTech churn MLOps pipeline. Code and docs use these words with this meaning.

- **Batch**: one production file of daily snapshots to score, for example `T1_normal` or `T2_drift`.
- **Model features**: the 18 model inputs (`FEATURE_COLUMNS` in `src/common/feature_engineering.py`):
  3 categorical, 10 numeric profile and survey columns, and 5 rolling features.
- **Feature pipeline**: the module that turns raw daily snapshots into rows with Model features
  (`build_features`). Training and inference both use it in the same way.

