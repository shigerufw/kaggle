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
| 1 | **`catboost_v2_raw_d7`** | CatBoost (`depth=7`) | `v0_raw` | `v2_tuning` | **0.835706** | 0.000540 | 650.7 | `fb84bfaf...` |
| 2 | **`xgb_v2_te_freq`** | XGBoost (`hist`, `max_bin=512`) | `v2_te_freq` | `v2_tuning` | **0.835546** | 0.000500 | 143.6 | `69bdb4e0...` |
| 3 | **`catboost_v1_engineered`** | CatBoost (`depth=6`) | `v1_engineered` | `feature_exp` | **0.835534** | 0.000497 | 538.7 | `5749e1e3...` |
| 4 | **`xgb_v1_engineered`** | XGBoost (`hist`) | `v1_engineered` | `feature_exp` | **0.835364** | 0.000455 | 54.7 | `ddf4d9c2...` |
| 5 | **`lgbm_v2_te_freq`** | LightGBM (`max_bin=511`) | `v2_te_freq` | `v2_tuning` | **0.835323** | 0.000510 | 145.6 | `0cbb702a...` |
| 6 | **`lgbm_v0_raw`** | LightGBM | `v0_raw` | `baseline` | **0.835083** | 0.000471 | 34.6 | `0121cea2...` |
| 7 | **`lgbm_v1_engineered`** | LightGBM | `v1_engineered` | `feature_exp` | **0.834611** | 0.000558 | 43.0 | `6fba2a81...` |
| 8 | **`pytorch_resnet_v2`** | PyTorch Tabular ResNet (MPS) | `v2_freq_group` | `deep_learning` | **0.833186** | 0.000450 | 222.4 | `c7b85ed6...` |
| 9 | **`logreg_v0_raw`** | Logistic Regression | `v0_raw` | `baseline` | **0.831048** | 0.000402 | 15.7 | `95e4ee01...` |

---

## 3. Key Modeling Insights

1. **Strong linear baseline:** Even a simple scaled + OHE Logistic Regression reaches **`0.83105`** OOF ROC AUC in 15.7s, confirming strong monotonic/additive signal in the underlying HR scores.
2. **Controlled ablation value:** Adding all 13 engineered features **reduced** LightGBM OOF ROC AUC slightly (`0.83508` → `0.83461`, `-0.00047`)—likely due to higher-cardinality `dept_x_role` (200 combinations) and collinear ratio features splitting tree capacity. This motivates selective feature pruning (testing `v0_raw` on CatBoost and XGBoost, and keeping only validated engineered features).
3. **Speed vs. accuracy trade-off:** **XGBoost (`hist`, native categoricals)** achieves `0.83536` in **54.7s** (~10× faster than CatBoost's 538.7s for `0.83553`), making XGBoost and LightGBM ideal candidates for fast Optuna hyperparameter tuning with nested MLflow child runs.
4. **Tight fold stability:** Every model has `cv_roc_auc_std ≈ 0.00040–0.00056`, confirming rock-solid CV reliability across all 5 folds.
