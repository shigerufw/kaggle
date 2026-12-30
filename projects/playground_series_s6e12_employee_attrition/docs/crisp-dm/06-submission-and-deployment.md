# 06 — Ensembling, Submission & Next Iterations (CRISP-DM Phase 6)

> **Source Notebook:** [`notebooks/05_ensembling_and_submission.ipynb`](../../notebooks/05_ensembling_and_submission.ipynb)  
> **Reusable Module:** [`src/s6e12_attrition/submission.py`](../../src/s6e12_attrition/submission.py)  
> **Output Artifact:** `data/output/submission_ensemble.csv` (git-ignored, also logged to MLflow)

---

## 1. OOF Ensembling Results

Blending all 5 MLflow-tracked models (`catboost_v1_engineered`, `xgb_v1_engineered`, `lgbm_v0_raw`, `lgbm_v1_engineered`, `logreg_v0_raw`):

| Strategy | OOF ROC AUC | Gain vs. Best Single Model (`0.835534`) |
|---|---:|---:|
| **Equal-weight probability blend** *(selected)* | **0.83555** | `+0.00002` |
| Equal-weight rank average | 0.83553 | `~0.00000` |
| SLSQP probability blend | 0.83555 | `+0.00002` |

- **Logged MLflow Run:** `ensemble_equal_prob_blend` (`run_id=84962ecb194d43d29ee272a8911cbd95`, `stage=ensemble`)

---

## 2. Validated Kaggle Submission (`data/output/submission_ensemble.csv`)

All submission checks passed automatically via `save_submission()` and post-export assertions:
- **Row count:** `299,867` (exact match with `test.csv` and `sample_submission.csv`)
- **Columns & ID alignment:** `['id', 'attrition']`, IDs `699689`…`999555` verified exact
- **Integrity:** 0 `NaN`, 0 `inf`, all probabilities strictly within `[0, 1]`
- **Prediction distribution:**
  - `mean = 0.178042` (matches training target prevalence `0.17792` to 3 decimal places)
  - `std = 0.190196`, `min = 0.001060`, `median = 0.103272`, `max = 0.958338`

---

## 3. Recommended Next Iterations (v2 Roadmap)

1. **Gradient-free / logit meta-stacking:** Because `roc_auc_score` is piecewise-constant, finite-difference `SLSQP` stayed at uniform weights (`0.20` each, including `logreg_v0_raw`). Replacing SLSQP with **LogisticRegression / Ridge stacking on log-odds (`scipy.special.logit`)** or **Optuna / Nelder-Mead** weight search will downweight weaker models and unlock a larger ensemble gain.
2. **Feature selection ablation:** Test `v0_raw` on **CatBoost** and **XGBoost** (since `v0_raw` outperformed `v1_engineered` on LightGBM by `+0.00047`), and test targeted out-of-fold target encoding / frequency encoding.
3. **Hyperparameter tuning in MLflow:** Enable `RUN_OPTUNA = True` in `03_modeling_mlflow.ipynb` to log nested Optuna trials for LightGBM and XGBoost.
4. **Additional model diversity:** Add a shallow **MLP / TabNet / RealMLP** neural baseline on standardized + embedded features to lower OOF correlation with GBDTs.
