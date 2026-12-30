# 05 — Model Evaluation & Error Analysis (CRISP-DM Phase 5)

> **Source Notebook:** [`notebooks/04_evaluation_and_error_analysis.ipynb`](../../notebooks/04_evaluation_and_error_analysis.ipynb)  
> **Reusable Module:** [`src/s6e12_attrition/evaluation.py`](../../src/s6e12_attrition/evaluation.py)  
> **Generated Figures:** [`eval_01_roc_pr_calibration.png`](../../reports/figures/eval_01_roc_pr_calibration.png), [`eval_02_subgroup_performance.png`](../../reports/figures/eval_02_subgroup_performance.png), [`eval_03_oof_correlation.png`](../../reports/figures/eval_03_oof_correlation.png)

---

## 1. Multi-Metric OOF Comparison (`n = 699,689`)

| Model | ROC AUC (Primary) | PR AUC | Log Loss | Brier Score |
|---|---:|---:|---:|---:|
| **`catboost_v1_engineered`** | **0.835534** | **0.541249** | **0.351091** | **0.109832** |
| **`xgb_v1_engineered`** | 0.835364 | 0.540973 | 0.351237 | 0.109877 |
| **`lgbm_v0_raw`** | 0.835083 | 0.540152 | 0.351515 | 0.109984 |
| **`lgbm_v1_engineered`** | 0.834611 | 0.539415 | 0.351874 | 0.110082 |
| **`logreg_v0_raw`** | 0.831048 | 0.531610 | 0.355551 | 0.111218 |

**Key observation:** The ranking is **100% consistent** across all four metrics (ROC AUC, PR AUC, Log Loss, and Brier Score)—CatBoost leads on both ranking quality and probability calibration, followed closely by XGBoost and LightGBM (`v0_raw`).

---

## 2. Diagnostic Curves & Calibration

- **ROC & PR Curves:** All three GBDT families dominate Logistic Regression across the full operating range, with the sharpest lift in the top-risk deciles.
- **Calibration Curve (10 Quantile Bins):** GBDT predicted probabilities track the diagonal closely (`Brier ≈ 0.1098`), meaning raw probabilities are already well-calibrated without post-hoc Platt scaling or isotonic regression.

*Figure:* [`reports/figures/eval_01_roc_pr_calibration.png`](../../reports/figures/eval_01_roc_pr_calibration.png)

---

## 3. Subgroup Performance Audit (`catboost_v1_engineered`)

Subgroup ROC AUC was audited across `department`, `work_mode`, `job_level`, and `uses_ai_tools_at_work` to verify that no organizational segment suffers degraded discrimination.

*Figure:* [`reports/figures/eval_02_subgroup_performance.png`](../../reports/figures/eval_02_subgroup_performance.png)

---

## 4. OOF Diversity Check

The pairwise correlation matrix of OOF predicted probabilities (`eval_03_oof_correlation.png`) confirms high agreement among the tree ensembles alongside complementary diversity from the linear baseline and distinct GBDT split strategies (symmetric CatBoost trees vs. depth-wise XGBoost vs. leaf-wise LightGBM), supporting OOF ensembling in Phase 6.

*Figure:* [`reports/figures/eval_03_oof_correlation.png`](../../reports/figures/eval_03_oof_correlation.png)
