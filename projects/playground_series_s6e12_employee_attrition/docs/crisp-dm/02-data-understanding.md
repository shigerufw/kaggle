# 02 — Data Understanding (CRISP-DM Phase 2)

> **Source Notebook:** [`notebooks/01_data_understanding.ipynb`](../../notebooks/01_data_understanding.ipynb)  
> **Generated Figures:** [`reports/figures/eda_01_*.png` – `eda_09_*.png`](../../reports/figures/)

---

## 1. Dataset Inventory & Integrity

| File | Rows | Columns | Missing Values | Duplicate Rows (excl. `id`) |
|---|---:|---:|---:|---:|
| `data/raw/train.csv` | **699,689** | 29 (`id` + 27 features + `attrition`) | 0 (0.00%) | 0 |
| `data/raw/test.csv` | **299,867** | 28 (`id` + 27 features) | 0 (0.00%) | 0 |
| `data/raw/sample_submission.csv` | **299,867** | 2 (`id`, `attrition`) | 0 (0.00%) | — |

- **Zero missingness** across all 27 raw features in both `train.csv` and `test.csv`.
- **Zero exact duplicates** inside `train.csv` or across `train + test` (excluding `id`).
- **Exact categorical support alignment:** every category observed in `test.csv` is present in `train.csv`, eliminating unseen-category drift at inference time.
- **No ID or ordering leak:** `corr(id, attrition) = -0.00077` and lag-1 target autocorrelation is `0.00106`, confirming row order carries no signal.

---

## 2. Target Class Balance (`attrition`)

| Class | Count | Share |
|---|---:|---:|
| `No` (`0`, retained) | 575,202 | **82.21%** |
| `Yes` (`1`, attrition) | 124,487 | **17.79%** |

The target is moderately imbalanced (~4.6:1 negative-to-positive ratio). Because the competition metric is **ROC AUC** (rank-based), artificial oversampling/SMOTE is unnecessary and can distort probability calibration. Instead, we use **Stratified 5-Fold CV** (`random_state=42`) and evaluate predicted probabilities directly.

*Figure:* [`reports/figures/eda_01_target_distribution.png`](../../reports/figures/eda_01_target_distribution.png)

---

## 3. Feature Schema Overview (27 Raw Features)

| Group | Features | Count |
|---|---|---:|
| **Psychometric & HR Scores** | `burnout_score`, `engagement_score`, `manager_support_score`, `work_life_balance_score`, `performance_rating`, `last_review_score`, `perceived_ai_job_risk` | 7 |
| **Career & Demographics** | `age`, `job_level`, `years_at_company`, `total_working_years`, `years_since_promotion`, `num_prior_companies` | 6 |
| **Compensation** | `monthly_income`, `stock_option_level`, `salary_hike_pct` | 3 |
| **Workload & Commute** | `commute_minutes`, `overtime_hours_per_week`, `business_travel_days_per_year`, `training_hours` | 4 |
| **Categorical (Nominal / Ordinal)** | `gender` (4), `marital_status` (3), `education_level` (4), `department` (8), `job_role` (25), `work_mode` (3) | 6 |
| **Boolean** | `uses_ai_tools_at_work` | 1 |

---

## 4. Univariate Signal & Distribution Shape Audit

### 4.1 Numeric Distribution Shape, Skewness, Discretization & Univariate ROC AUC

Auditing all 20 numeric features reveals three critical structural properties of this synthetic dataset:
1. **Psychometric workplace-experience scores dominate marginal separation** (`engagement_score` `0.7785`, `burnout_score` `0.7784`, `manager_support_score` `0.7136`, `work_life_balance_score` `0.6812`, `overtime_hours_per_week` `0.6643`).
2. **Moderate right skew on four columns:** `years_since_promotion` (`+1.17`), `overtime_hours_per_week` (`+1.13`), `business_travel_days_per_year` (`+1.01`), and `monthly_income` (`+0.77`) — motivating `log1p` / quantile transforms for linear and neural models.
3. **Synthetic generator discretization & exact-integer spikes:** Continuous float columns have excess probability mass on exact `.0` integers (`total_working_years`: `49.3%` exact ints; `years_at_company`: `23.6%`; `years_since_promotion`: `18.5%`; `last_review_score`: `16.9%`; `burnout_score`: `14.2%`) and boundary clamping (`last_review_score` has `7.95%` at `10.0`; `burnout_score` has `3.35%` at `1.0`). Furthermore, `monthly_income` consists of **5,446 distinct exact integer tokens** that encode discrete step-function signal.

| Feature | Unique Values | Range `[min, max]` | Skewness | `% Integer (.0)` | `% at Min / Max` | Univariate ROC AUC |
|---|---:|---|---:|---:|---:|---:|
| **`engagement_score`** | 91 | `[1.0, 10.0]` | `-0.11` | 11.0% | 0.01% / 0.26% | **0.7785** |
| **`burnout_score`** | 91 | `[1.0, 10.0]` | `+0.16` | 14.2% | 3.35% / 0.01% | **0.7784** |
| **`manager_support_score`** | 91 | `[1.0, 10.0]` | `-0.17` | 12.5% | 0.13% / 2.59% | **0.7136** |
| **`work_life_balance_score`** | 90 | `[1.0, 9.9]` | `-0.25` | 10.0% | 0.02% / 0.00% | **0.6812** |
| **`overtime_hours_per_week`** | 320 | `[0.0, 34.8]` | `+1.13` | 10.1% | 0.01% / 0.00% | **0.6643** |
| **`performance_rating`** | 4 | `[2.0, 5.0]` | `-0.16` | 100.0% | 0.98% / 2.80% | **0.6245** |
| **`salary_hike_pct`** | 218 | `[0.0, 22.6]` | `-0.10` | 9.1% | 0.02% / 0.00% | **0.6227** |
| `years_since_promotion` | 112 | `[0.0, 11.1]` | `+1.17` | 18.5% | 8.75% / 0.00% | 0.5859 |
| `perceived_ai_job_risk` | 91 | `[1.0, 10.0]` | `-0.11` | 13.0% | 2.88% / 0.10% | 0.5785 |
| `commute_minutes` | 72 | `[0.0, 71.0]` | `-0.43` | 100.0% | 2.58% / 0.02% | 0.5729 |
| `last_review_score` | 65 | `[2.9, 10.0]` | `-0.31` | 16.9% | 0.00% / 7.95% | 0.5650 |
| `monthly_income` | 5,446 | `[1500, 21073]` | `+0.77` | 100.0% | 0.00% / 0.00% | 0.5407 |
| `job_level` | 5 | `[1.0, 5.0]` | `+0.27` | 100.0% | 9.09% / 7.67% | 0.5384 |
| `years_at_company` | 182 | `[0.0, 18.1]` | `-0.19` | 23.6% | 5.04% / 0.00% | 0.5341 |
| `total_working_years` | 285 | `[0.0, 30.4]` | `-0.29` | 49.3% | 0.06% / 0.00% | 0.5255 |
| `age` | 44 | `[21.0, 64.0]` | `+0.20` | 100.0% | 4.30% / 0.02% | 0.5249 |
| `num_prior_companies` | 9 | `[0.0, 8.0]` | `+0.59` | 100.0% | 14.17% / 0.00% | 0.5243 |
| `training_hours` | 50 | `[0.0, 49.0]` | `-0.09` | 100.0% | 2.25% / 0.07% | 0.5128 |
| `stock_option_level` | 4 | `[0.0, 3.0]` | `+0.72` | 100.0% | 38.42% / 4.91% | 0.5107 |
| `business_travel_days_per_year` | 39 | `[0.0, 38.0]` | `+1.01` | 100.0% | 0.01% / 0.00% | 0.5069 |

*Figures:* [`eda_02_numeric_target_correlation.png`](../../reports/figures/eda_02_numeric_target_correlation.png), [`eda_03_top_numeric_distributions.png`](../../reports/figures/eda_03_top_numeric_distributions.png), [`eda_06_correlation_heatmap.png`](../../reports/figures/eda_06_correlation_heatmap.png)

### 4.2 Career-Timeline Anomalies & Boundary Clamping (Do NOT Drop or Clip!)

Before deciding whether to clean or drop logically impossible rows (a common mistake on synthetic datasets), we measured the attrition rate of flagged vs. non-flagged employees:

| Anomaly / Boundary Flag | Count | `% of Train` | Attrition (Flag = True) | Attrition (Flag = False) | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| **`years_since_promotion > years_at_company`** | 876 | 0.13% | **26.60%** | 17.78% | **`+8.82 pp`** |
| `implied_start_age < 18` (`age - total_working_years < 18`) | 249 | 0.04% | **20.88%** | 17.79% | **`+3.09 pp`** |
| `years_at_company > total_working_years` | 2,065 | 0.30% | 18.69% | 17.79% | `+0.90 pp` |
| **Any HR score clamped at `10.0`** | 73,703 | 10.53% | **9.90%** | 18.72% | **`−8.82 pp`** |
| **Any HR score clamped at `1.0`** | 43,281 | 6.19% | **6.11%** | 18.56% | **`−12.45 pp`** |

**Decision:** These anomalies are **not data corruption to be removed** — they are informative synthetic-generator artifacts carrying up to **12.5 percentage points** of attrition shift. We **preserve all rows intact** and encode these flags explicitly in Phase 3 (`02_data_preparation.ipynb`).

*Figure:* [`reports/figures/eda_07_anomalies_and_discretization.png`](../../reports/figures/eda_07_anomalies_and_discretization.png)

---

## 5. Signal vs. Noise Audit: Should We Retire Any Raw Variables?

To test whether any of the 27 raw features act as pure split-diluting noise, we ran two Fold-1 diagnostics on a baseline LightGBM (`v0_raw`, Fold-1 ROC AUC = `0.835128`):
1. **Permutation Importance** (all 27 raw features on the `139,938`-row Fold-1 validation set).
2. **Leave-One-Feature-Out (LOFO) Retraining** on the 8 weakest features.

### 5.1 Top Drivers vs. Weakest Variables (Permutation Importance)

- **Top 10 Core Drivers (>95% of permutation importance):** `burnout_score` (`+0.059657`), `engagement_score` (`+0.043616`), `manager_support_score` (`+0.011274`), `years_since_promotion` (`+0.006711`), `salary_hike_pct` (`+0.006099`), `perceived_ai_job_risk` (`+0.005985`), `overtime_hours_per_week` (`+0.005611`), `job_role` (`+0.002130`), `work_life_balance_score` (`+0.002129`), and `work_mode` (`+0.002075`).
- **Bottom 8 Weak / Noise Candidates:** `training_hours` (`+0.000216`), `marital_status` (`+0.000037`), `department` (`+0.000024`), `gender` (`+0.000016`), `uses_ai_tools_at_work` (`+0.000009`), `stock_option_level` (`-0.000005`), `business_travel_days_per_year` (`-0.000005`), and `education_level` (`-0.000038`).

### 5.2 Leave-One-Feature-Out (LOFO) Ablation Results

| Dropped Raw Feature | Fold-1 ROC AUC Without Feature | Delta vs. `v0_raw` (`0.835128`) | Interpretation |
|---|---:|---:|---|
| **`business_travel_days_per_year`** | **0.835331** | **`+0.000202`** | Pure noise in standalone GBDT — **retire candidate** |
| **`stock_option_level`** | **0.835317** | **`+0.000189`** | Weak standalone, but check ratio interactions first |
| `training_hours` | 0.835313 | `+0.000184` | Weak marginal lift; monitor in multi-feature ablation |
| **`uses_ai_tools_at_work`** | **0.835300** | **`+0.000172`** | Near-zero marginal spread (`17.73%` vs `17.89%`) — **retire candidate** |
| `marital_status` | 0.835284 | `+0.000155` | Weak standalone |
| `department` | 0.835243 | `+0.000114` | Largely subsumed by `job_role` (25 levels) |
| **`education_level`** | **0.835243** | **`+0.000114`** | Negative permutation importance — **retire candidate** |
| `gender` | 0.835079 | `-0.000049` | **Keep** — removing slightly hurts AUC |

**Decision:** Directly confirms that **noise pruning is a high-leverage preprocessing lever** (validated further in Phase 3, where dropping the 3 cleanest noise columns jumps Fold-1 LightGBM by **`+0.000367`**!).

*Figure:* [`reports/figures/eda_08_permutation_importance_and_lofo.png`](../../reports/figures/eda_08_permutation_importance_and_lofo.png)

---

## 6. Categorical & Regime Shift Deep-Dive (`work_mode`)

Among categorical attributes, **`work_mode`** exhibits a >2× spread in attrition rate, and a regime-level audit proves that **every major psychometric driver loses 1.5–3.4 points of univariate ROC AUC inside the `Onsite` regime** compared to `Remote`:

| `work_mode` | Employees | Attrition Rate | `engagement` AUC | `burnout` AUC | `manager_support` AUC | `work_life_balance` AUC | `overtime` AUC | `commute_minutes` AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Remote** | 143,068 | **11.26%** | **0.7853** | **0.7831** | **0.7155** | **0.6890** | **0.6688** | 0.5157 |
| **Hybrid** | 360,070 | **17.11%** | 0.7772 | 0.7764 | 0.7141 | 0.6727 | 0.6649 | **0.5409** |
| **Onsite** | 196,551 | **23.79%** | **0.7649** | **0.7542** | **0.7079** | **0.6553** | **0.6537** | 0.5343 |

**Insight:** This explains mechanistically why our models achieve `0.8398` ROC AUC on `Remote` employees but only `0.8199` on `Onsite` employees — `Onsite` carries both the highest base attrition rate and flatter psychometric separation, whereas `commute_minutes` gains relative importance for `Hybrid` and `Onsite`. This motivates `work_mode`-conditioned group features and `work_mode`-specialist models.

*Figures:* [`eda_04_categorical_attrition_rates.png`](../../reports/figures/eda_04_categorical_attrition_rates.png), [`eda_05_job_role_attrition.png`](../../reports/figures/eda_05_job_role_attrition.png), [`eda_09_work_mode_regime_analysis.png`](../../reports/figures/eda_09_work_mode_regime_analysis.png)

---

## 7. Adversarial Validation (Train vs. Test Shift Check)

A 3-fold LightGBM classifier trained on `50,000` train vs. `50,000` test rows (`is_test` binary label) achieved:

- **Adversarial Validation ROC AUC = `0.4983`**

**Conclusion:** Train and test are statistically indistinguishable (`AUC ≈ 0.50`). Local **Stratified 5-Fold CV** is a highly reliable proxy for the Kaggle leaderboard.

---

## 8. v5 Signal Audit: Where Can Improvement Still Come From?

> **Notebook:** [`notebooks/09_v5_signal_audit.ipynb`](../../notebooks/09_v5_signal_audit.ipynb)

| Question | Test | Result |
|---|---|---|
| How noisy is the public score? | Score the same predictions on 60 random subsets of 59,973 rows | Standard deviation `0.0018`; choose submissions by OOF score |
| What would `0.85` need? | Add a simulated hidden effect to our calibrated predictions | An independent effect with log-odds sd of about `0.65`; no known model has found one |
| Is `Onsite` badly modelled? | Compare actual AUC with the AUC implied by the predicted probabilities | No: `0.81990` actual vs `0.81971` implied. These employees are harder to rank |
| Are we limited by data volume? | Learning curve on fold 1 | Partly: `0.83528` with half the rows, `0.83590` with all. Shrinkage and averaging help |
| Does the original 5,000-row dataset help? | Add its rows, or a model score from it, on fold 1 | No: changes of `+0.00009` and `+0.00004`, within one-fold noise |
| Does `monthly_income` still hide signal? | Cross-fitted correction built from ensemble errors | No: every setting lowers AUC |

### 8.1 Recovered generator equations

Fitted on the original dataset, then checked on the competition data:

| Column | Equation | R² original | R² competition |
|---|---|---:|---:|
| `burnout_score` | `3.37 + 0.186*overtime - 0.252*manager_support + 0.014*commute + 0.108*ai_risk + 0.411*onsite` | 0.469 | 0.450 |
| `work_life_balance_score` | `8.43 - 0.136*overtime - 0.229*burnout - 0.014*commute` | 0.509 | 0.500 |
| `engagement_score` | `4.68 + 0.398*manager_support - 0.363*burnout + 0.056*salary_hike` | 0.542 | 0.580 |
| `monthly_income` | `1639 + 1550*job_level + 69.8*total_working_years` | 0.607 | 0.584 |

Two generator limits are also visible: `total_working_years == age - 20` in 45.6% of rows, and `years_since_promotion == years_at_company` in 10.8%.

### 8.2 Corrections to earlier sections

- **Section 5.2:** the `+0.000367` gain from dropping three noise columns came from one seed. Across four seeds of a different LightGBM setup it averaged `+0.000087`.
- **Section 6:** the `Onsite` gap is real but mostly not fixable, so `work_mode` specialist models are no longer planned.

*Figure:* [`eda_10_headroom_simulation.png`](../../reports/figures/eda_10_headroom_simulation.png)
