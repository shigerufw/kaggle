# 06 — Ensembling, Submission & Next Iterations (CRISP-DM Phase 6)

> **Current version: v6, OOF ROC AUC `0.837266`, public leaderboard `0.83869`** (scored with the Colab export). See [section 5](#5-v6-ensemble-and-submission-current). Sections 1-3 record v4 and are kept for history.

> **Source Notebook:** [`notebooks/05_ensembling_and_submission.ipynb`](../../notebooks/05_ensembling_and_submission.ipynb)  
> **Reusable Module:** [`src/s6e12_attrition/submission.py`](../../src/s6e12_attrition/submission.py)  
> **Output Artifact:** `data/output/submission_ensemble.csv` (git-ignored, also logged to MLflow)

---

## 1. OOF Ensembling Results (v4 — 17 Models incl. #1 Single Model EBM/GA2M, Staircase GLM & PyTorch TabM)

Comparing Level-2 / Level-3 ensembling strategies across all 17 MLflow-tracked models (`data/output/oof_*.npy`):

| Strategy | OOF ROC AUC | Gain vs. v3 Ensemble (`0.836694`) | Gain vs. v1 Ensemble (`0.835551`) |
|---|---:|---:|---:|
| **Logit Meta-Stacker (`C=0.25`, 5-fold CV)** *(selected)* | **0.836736** | **`+0.000042`** | **`+0.001185`** |
| Greedy AUC Hill-Climbing (log-odds) | 0.836704 | `+0.000010` | `+0.001153` |
| `work_mode` Platt-Calibrated Logit Stacker | 0.836725 | `+0.000031` | `+0.001174` |
| Shallow LightGBM Level-2 Meta-Learner (with family contrasts) | 0.836510 | `-0.000184` | `+0.000959` |
| PyTorch MLP Level-2 Meta-Learner (MPS) | 0.836320 | `-0.000374` | `+0.000769` |

- **Logged MLflow Run:** `ensemble_v4_17models_logit_meta_stacker` (`run_id=5f879cc2145f4fe3bfbc0187504128ec`, `stage=ensemble`)
- **Top Hill-Climbing Non-Zero Weights:** **`ebm_v4_ga2m` (`0.3049`)**, `lgbm_v3_extratrees` (`0.1867`), `catboost_v2_raw_d7` (`0.1556`), `xgb_v2_te_freq` (`0.1307`), `staircase_ohe_glm_v3` (`0.1060`), `xgb_v1_engineered` (`0.0960`), `lgbm_v2_te_freq` (`0.0200`).
- **Benchmark Progression:** v1 OOF `0.83555` (Public LB `0.83676`) → v2 OOF `0.836122` → v3 OOF `0.836694` → **v4 OOF `0.836736`**.

---

## 2. Validated Kaggle Submission (`data/output/submission_ensemble.csv`)

All submission checks passed automatically via `save_submission()` and post-export assertions:
- **Row count:** `299,867` (exact match with `test.csv` and `sample_submission.csv`)
- **Columns & ID alignment:** `['id', 'attrition']`, IDs `699689`…`999555` verified exact
- **Integrity:** 0 `NaN`, 0 `inf`, all probabilities strictly within `[0, 1]`
- **Prediction distribution:**
  - `mean = 0.178126` (matches training target prevalence `0.17792` to 3 decimal places)
  - `min = 0.000517`, `max = 0.957777`

---

## 3. Recommended Next Iterations (v4 Roadmap)

1. **Original Reference Dataset (`employee_attrition_hr_2026.csv`, 5,000 rows):** Audit overlap/shift and test original-dataset target-rate/count lookups, kNN distance/target features, and fold-only training append (never touching validation folds).
2. **Expanded 40-Pair Staircase GLM v4 + True Residual Boosting (`init_score` / `base_margin`):** Harvest remaining `monthly_income` residual signal (`+0.00840` 5-fold corr) and boost GBDTs directly on `init_score = oof_glm_v4_logit`.
3. **Orthogonal Non-GBDT Families:** Add `RealMLP` (`pytabkit`), Explainable Boosting Machine (`interpret` GA2M/EBM), CatBoost `max_ctr_complexity=4` (`depth=7`), LightGBM `DART`, and `TabM v4` (`n_heads=16` + PLE + SWA).
4. **Regime Specialist & Soft Pseudo-Labeling:** Target the `0.81990` `Onsite` AUC gap with `work_mode`-specialist models and fold-clean soft pseudo-labeling on the `299,867` test rows.

---

## 4. v5 Ensemble and Submission

> **Notebook:** [`notebooks/15_v5_ensemble_and_submission.ipynb`](../../notebooks/15_v5_ensemble_and_submission.ipynb)  
> **MLflow run:** `ensemble_v5_clean_stack` (`0a821d4848ae41d0944824f94759a94c`)

A ridge logistic regression combines the logits of 18 of our own models: 11 earlier models without the leaky feature and 7 v5 models. No predictions from other Kaggle users are used.

| Step | OOF ROC AUC | Gain | Folds improved | Kept |
|---|---:|---:|---:|---|
| Clean earlier models (11) | 0.836693 | | | |
| + Round 1: hierarchical encoding (3) | 0.836940 | +0.000247 | 5/5 | Yes |
| + Experiment 1: nested GLM (2) | 0.836971 | +0.000030 | 5/5 | Yes |
| + Experiment 2: conditional network (2) | 0.837036 | +0.000065 | 5/5 | Yes |
| + Experiment 3: evidence fusion (3) | 0.837055 | +0.000019 | 4/5 | No |
| **Final, with tuned penalty (18 models)** | **0.837049** | | | |

**File checks:** 299,867 rows, IDs match the sample, all probabilities within 0-1, mean `0.17803` against a training rate of `0.17792`. The previous file is kept as `data/output/submission_ensemble_v4.csv`.

**Public leaderboard (submitted 2026-12-30):** `0.83845`, a new personal best, rank 1318 at the time of submission.

| | Previous best | v5 | Gain |
|---|---:|---:|---:|
| Public score | 0.83816 | **0.83845** | +0.00029 |
| OOF ROC AUC (v4 vs v5) | 0.836719 | **0.837049** | +0.00033 |

The public gain is close to the OOF gain, which is consistent with the improvement being real. It is one score on a noisy subset, so keep choosing submissions by OOF. The OOF row assumes the previous best was the v4 file; Kaggle's message does not name it.

### 4.1 About the 0.85 goal

The goal was not reached. Public leaderboard scores near 0.846-0.848 are reported, but public write-ups attribute scores above 0.84 to tuning on the public leaderboard, and stacks of more than 350 public models report about `0.8378` OOF. The audit in [02 - Data Understanding](02-data-understanding.md) shows that 0.85 would need a large effect no known model has found.

### 4.2 Possible next steps

1. Average the conditional network over more column orders and seeds. *Done in v6.*
2. Add seeds to `xgb_v5_hier_d3` and `cat_v5_hier_d4`, which currently use one.
3. Rebuild the other leaky v3 models with the nested GLM feature.
4. ~~Blend community predictions.~~ Rejected on 2026-12-30: this project uses only its own models.

*Figure:* [`model_05_v5_ensemble_progress.png`](../../reports/figures/model_05_v5_ensemble_progress.png)

---

## 5. v6 Ensemble and Submission (Current)

> **Notebook:** [`notebooks/17_v6_ensemble_and_submission.ipynb`](../../notebooks/17_v6_ensemble_and_submission.ipynb)  
> **MLflow runs:** `ensemble_v6_stack` (`4fb4c1e74e914fdba121904308a094ef`), `condnet_v6_mean` (`20afc52968f7400fa445acd0dd453cbe`)

v6 adds one model to the v5 ensemble: the split-number network averaged over six column orders, five of them trained on Google Colab.

| Step | OOF ROC AUC | Gain | Folds improved | Kept |
|---|---:|---:|---:|---|
| v5 ensemble (18 models) | 0.837049 | | | |
| **+ `condnet_v6_mean`** | **0.837266** | +0.000218 | 5/5 | Yes |
| + `condnet_v6_head` | 0.837281 | +0.000015 | 5/5 | No, below the 0.00002 gate |

The file exported by Colab includes `condnet_v6_head`. It ranks the test rows almost identically (rank correlation `0.99997`).

**File checks:** 299,867 rows, IDs match the sample, all probabilities within 0-1, mean `0.17801` against a training rate of `0.17792`. `submission_ensemble.csv` now holds v6; v5 is kept as `submission_ensemble_v5.csv`.

**Public leaderboard (submitted 2026-12-30):** `0.83869`, a new personal best. The submitted file is the Colab export, which includes `condnet_v6_head`. The local 19-model file has not been submitted and should score almost the same.

| | v5 | v6 (Colab export) | Gain |
|---|---:|---:|---:|
| Public score | 0.83845 | **0.83869** | +0.00024 |
| OOF ROC AUC | 0.837049 | **0.837281** | +0.00023 |

The public gain matches the OOF gain, so OOF remains a reliable guide for choosing models.
