# 06 — Ensembling, Submission & Next Iterations (CRISP-DM Phase 6)

> **Source Notebook:** [`notebooks/05_ensembling_and_submission.ipynb`](../../notebooks/05_ensembling_and_submission.ipynb)  
> **Reusable Module:** [`src/s6e12_attrition/submission.py`](../../src/s6e12_attrition/submission.py)  
> **Output Artifact:** `data/output/submission_ensemble.csv` (git-ignored, also logged to MLflow)

---

## 1. OOF Ensembling Results (v3 — 16 Models incl. Staircase GLM, Structural Residuals & PyTorch TabM)

Comparing four Level-2 ensembling strategies across all 16 MLflow-tracked models (`data/output/oof_*.npy`):

| Strategy | OOF ROC AUC | Gain vs. v2 Ensemble (`0.836122`) | Gain vs. v1 Ensemble (`0.835551`) |
|---|---:|---:|---:|
| **Logit Meta-Stacker (5-fold CV)** *(selected)* | **0.836694** | **`+0.000572`** | **`+0.001143`** |
| Greedy AUC Hill-Climbing (log-odds) | 0.83667 | `+0.00055` | `+0.00112` |
| Hybrid Blend (`0.60 Logit + 0.40 GBDT L2`) | 0.83665 | `+0.00053` | `+0.00110` |
| Shallow GBDT Level-2 Meta-Learner | 0.83646 | `+0.00034` | `+0.00091` |

- **Logged MLflow Run:** `ensemble_logit_meta_stacker` (`run_id=35cabb162c0949618aacb22caad61f5c`, `stage=ensemble`)
- **Top Hill-Climbing Non-Zero Weights:** `lgbm_v3_gen_shallow` (`0.2354`), `catboost_v2_raw_d7` (`0.1569`), `staircase_ohe_glm_v3` (`0.1530`), `xgb_v2_te_freq` (`0.1154`), `lgbm_v3_extratrees` (`0.1018`), `catboost_v1_engineered` (`0.0931`), `xgb_v1_engineered` (`0.0754`), `catboost_v3_dual_ctr` (`0.0490`), `lgbm_v2_te_freq` (`0.0200`).
- **Benchmark Progression:** v1 OOF `0.83555` (Public LB `0.83676`) → v2 OOF `0.836122` → **v3 OOF `0.836694`**.

---

## 2. Validated Kaggle Submission (`data/output/submission_ensemble.csv`)

All submission checks passed automatically via `save_submission()` and post-export assertions:
- **Row count:** `299,867` (exact match with `test.csv` and `sample_submission.csv`)
- **Columns & ID alignment:** `['id', 'attrition']`, IDs `699689`…`999555` verified exact
- **Integrity:** 0 `NaN`, 0 `inf`, all probabilities strictly within `[0, 1]`
- **Prediction distribution:**
  - `mean = 0.178175` (matches training target prevalence `0.17792` to 3 decimal places)
  - `min = 0.000825`, `max = 0.959893`

---

## 3. Recommended Next Iterations (v4 Roadmap)

1. **Original Reference Dataset (`employee_attrition_hr_2026.csv`, 5,000 rows):** Audit overlap/shift and test original-dataset target-rate/count lookups, kNN distance/target features, and fold-only training append (never touching validation folds).
2. **Expanded 40-Pair Staircase GLM v4 + True Residual Boosting (`init_score` / `base_margin`):** Harvest remaining `monthly_income` residual signal (`+0.00840` 5-fold corr) and boost GBDTs directly on `init_score = oof_glm_v4_logit`.
3. **Orthogonal Non-GBDT Families:** Add `RealMLP` (`pytabkit`), Explainable Boosting Machine (`interpret` GA2M/EBM), CatBoost `max_ctr_complexity=4` (`depth=7`), LightGBM `DART`, and `TabM v4` (`n_heads=16` + PLE + SWA).
4. **Regime Specialist & Soft Pseudo-Labeling:** Target the `0.81990` `Onsite` AUC gap with `work_mode`-specialist models and fold-clean soft pseudo-labeling on the `299,867` test rows.
