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

---

## 5. v5 Evaluation

> **Notebook:** [`notebooks/15_v5_ensemble_and_submission.ipynb`](../../notebooks/15_v5_ensemble_and_submission.ipynb)

| Metric | v4 ensemble | v5 ensemble |
|---|---:|---:|
| **ROC AUC** | 0.836719 | **0.837049** |
| PR AUC | 0.544209 | 0.545034 |
| Log loss | 0.350034 | 0.349740 |
| Brier score | 0.109485 | 0.109387 |

ROC AUC improves in all five folds, by `+0.00022` to `+0.00038`, under both stacking seeds. v4 is re-scored here with the v5 ridge stacker; its original stacker gave `0.836736`.

### 5.1 Leakage audit

The first v5 stack scored `0.837140`, but its largest weight was `-0.54` on `xgb_v3_gen_d6`, a model trained on the leaky GLM feature. Such a model can be slightly anti-correlated with the validation labels, and a stacker can exploit that in cross-validation with no benefit on test data.

| Bank | Penalty 30 | Penalty 300 |
|---|---:|---:|
| All v5 models + all earlier models | 0.837235 | 0.837105 |
| Same, without the six models using the leaky feature | 0.837060 | 0.837055 |

The advantage grew as the penalty weakened and mostly disappeared without those models. We excluded them and report the lower score. The v2-v4 ensemble scores were stopped on validation folds, and v3 and v4 also contain leaky models, so they may be slightly flattering too.

---

## 6. v6 Evaluation

> **Notebook:** [`notebooks/17_v6_ensemble_and_submission.ipynb`](../../notebooks/17_v6_ensemble_and_submission.ipynb)

| Metric | v5 ensemble | v6 ensemble |
|---|---:|---:|
| **ROC AUC** | 0.837049 | **0.837266** |
| PR AUC | 0.545034 | 0.545536 |
| Log loss | 0.349740 | 0.349553 |
| Brier score | 0.109387 | 0.109325 |

ROC AUC improves in all five folds, by `+0.00014` to `+0.00032`, and by the same total under the second stacking seed (`+0.000217`).
