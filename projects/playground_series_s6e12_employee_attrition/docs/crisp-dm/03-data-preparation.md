# 03 — Data Preparation

> *To be populated alongside `notebooks/02_data_preparation.ipynb` and `src/s6e12_attrition/features.py` + `preprocessing.py`.*

## Principles
- **Strict leakage prevention:** All imputers, scalers, target encoders, and frequency encoders are fit strictly inside each CV training fold.
- **Reproducible splits:** Canonical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` shared across every MLflow run so OOF predictions are directly comparable and blendable.
- **Feature versioning:** Tag each feature set version (`feature_set=v0_raw`, `v1_ratios`, `v2_interactions`, etc.) as an MLflow parameter.
