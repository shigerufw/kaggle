# 04 — Modeling (with MLflow Experiment Tracking)

## Experiment Tracking Design
All modeling experiments are tracked using **MLflow** (`src/s6e12_attrition/tracking.py`):
- **Backend store:** Local SQLite database (`sqlite:///mlflow.db`, git-ignored).
- **Artifact root:** `mlartifacts/` (git-ignored).
- **Experiment name:** `playground-series-s6e12-employee-attrition`.

## Logged Per Run
- **Parameters:** `model_family`, `feature_set`, `n_splits`, `random_state`, and model hyperparameters.
- **Metrics:** `oof_roc_auc`, `cv_roc_auc_mean`, `cv_roc_auc_std`, `fold_<k>_roc_auc`, `fit_time_sec`.
- **Tags:** `stage` (`baseline` | `feature_exp` | `tuning` | `ensemble`), `git_commit`.
- **Artifacts:** OOF predictions, feature importance tables/plots, and model artifacts when promoted.

## Modeling Roadmap
1. **Baselines:** Logistic Regression, Random Forest, default LightGBM / XGBoost / CatBoost on raw features.
2. **Feature Engineering Iterations:** Controlled ablations logged with identical CV folds.
3. **Hyperparameter Tuning:** Optuna studies with nested MLflow child runs.
4. **Ensembling:** Rank/probability blending and ridge/logistic stacking of diverse OOF predictions queried from MLflow.
