# 04 — Modeling with MLflow Experiment Tracking (CRISP-DM Phase 4)

> **Source Notebook:** [`notebooks/03_modeling_mlflow.ipynb`](../../notebooks/03_modeling_mlflow.ipynb)  
> **Reusable Modules:** [`src/s6e12_attrition/tracking.py`](../../src/s6e12_attrition/tracking.py), [`src/s6e12_attrition/modeling.py`](../../src/s6e12_attrition/modeling.py)  
> **Generated Figure:** [`reports/figures/model_01_mlflow_comparison.png`](../../reports/figures/model_01_mlflow_comparison.png)

---

## 1. MLflow Experiment Tracking Architecture

All training, ablation, tuning, and ensembling runs are logged to a local SQLite MLflow backend:
- **Tracking URI:** `sqlite:///mlflow.db` (git-ignored)
- **Artifact Root:** `mlartifacts/` (git-ignored)
- **Experiment Name:** `playground-series-s6e12-employee-attrition`
- **Launch UI:**
  ```bash
  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  ```

Every run automatically records:
- **Tags:** `stage`, `feature_set`, `model_family`, `git_commit`
- **Parameters:** `n_splits=5`, `random_state=42`, model hyperparameters, and `mean_best_iteration`
- **Metrics:** `oof_roc_auc`, `cv_roc_auc_mean`, `cv_roc_auc_std`, `fold_1_roc_auc`…`fold_5_roc_auc`, `fit_time_sec`
- **Artifacts:** `oof_<run_name>.npy` and `test_<run_name>.npy`

---

## 2. 5-Fold Stratified CV Benchmark Leaderboard (MLflow)

All models were trained and evaluated on the exact same 5-fold Stratified CV splits (`n = 699,689`):

| Rank | MLflow Run Name | Model Family | Feature Set | Stage | OOF ROC AUC | Fold Std | Fit Time (s) | MLflow Run ID |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | **`catboost_v1_engineered`** | CatBoost | `v1_engineered` | `feature_exp` | **0.835534** | 0.000497 | 538.7 | `5749e1e38d584e0498b8a19f032f245d` |
| 2 | **`xgb_v1_engineered`** | XGBoost (`hist`) | `v1_engineered` | `feature_exp` | **0.835364** | 0.000455 | 54.7 | `ddf4d9c28062494eb691430c08c4cb58` |
| 3 | **`lgbm_v0_raw`** | LightGBM | `v0_raw` | `baseline` | **0.835083** | 0.000471 | 34.6 | `0121cea2de46489d855dd4bcebe592f5` |
| 4 | **`lgbm_v1_engineered`** | LightGBM | `v1_engineered` | `feature_exp` | **0.834611** | 0.000558 | 43.0 | `6fba2a815b9740749c28201c9ee400c2` |
| 5 | **`logreg_v0_raw`** | Logistic Regression | `v0_raw` | `baseline` | **0.831048** | 0.000402 | 15.7 | `95e4ee016bec46a7ac83e4fa5caaeb60` |

---

## 3. Key Modeling Insights

1. **Strong linear baseline:** Even a simple scaled + OHE Logistic Regression reaches **`0.83105`** OOF ROC AUC in 15.7s, confirming strong monotonic/additive signal in the underlying HR scores.
2. **Controlled ablation value:** Adding all 13 engineered features **reduced** LightGBM OOF ROC AUC slightly (`0.83508` → `0.83461`, `-0.00047`)—likely due to higher-cardinality `dept_x_role` (200 combinations) and collinear ratio features splitting tree capacity. This motivates selective feature pruning (testing `v0_raw` on CatBoost and XGBoost, and keeping only validated engineered features).
3. **Speed vs. accuracy trade-off:** **XGBoost (`hist`, native categoricals)** achieves `0.83536` in **54.7s** (~10× faster than CatBoost's 538.7s for `0.83553`), making XGBoost and LightGBM ideal candidates for fast Optuna hyperparameter tuning with nested MLflow child runs.
4. **Tight fold stability:** Every model has `cv_roc_auc_std ≈ 0.00040–0.00056`, confirming rock-solid CV reliability across all 5 folds.
