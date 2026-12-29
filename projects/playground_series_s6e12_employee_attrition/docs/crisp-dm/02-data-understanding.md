# 02 — Data Understanding (CRISP-DM Phase 2)

> **Source Notebook:** [`notebooks/01_data_understanding.ipynb`](../../notebooks/01_data_understanding.ipynb)  
> **Generated Figures:** [`reports/figures/eda_01_*.png` – `eda_06_*.png`](../../reports/figures/)

---

## 1. Dataset Inventory & Integrity

| File | Rows | Columns | Missing Values | Duplicate Rows (excl. `id`) |
|---|---:|---:|---:|---:|
| `data/raw/train.csv` | **699,689** | 29 (`id` + 27 features + `attrition`) | 0 (0.00%) | 0 |
| `data/raw/test.csv` | **299,867** | 28 (`id` + 27 features) | 0 (0.00%) | 0 |
| `data/raw/sample_submission.csv` | **299,867** | 2 (`id`, `attrition`) | 0 (0.00%) | — |

- **Zero missingness** across all 27 features in both train and test.
- **Exact categorical support alignment:** every category observed in `test.csv` is present in `train.csv`.

---

## 2. Target Class Balance (`attrition`)

| Class | Count | Share |
|---|---:|---:|
| `No` (`0`, retained) | 575,202 | **82.21%** |
| `Yes` (`1`, attrition) | 124,487 | **17.79%** |

The target is moderately imbalanced (~4.6:1 negative-to-positive ratio). Because the competition metric is **ROC AUC** (rank-based), we do not need artificial oversampling/SMOTE; instead we use **Stratified 5-Fold CV** and evaluate predicted probabilities directly.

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

## 4. Key Empirical Findings from EDA

### 4.1 Strongest Numeric Drivers
Psychometric workplace-experience features dominate attrition separation far more than demographics or raw pay:
1. **`engagement_score`** (negative relationship — univariate ROC AUC `0.7785`)
2. **`burnout_score`** (positive relationship — univariate ROC AUC `0.7784`)
3. **`manager_support_score`** (negative relationship — univariate ROC AUC `0.7136`)
4. **`work_life_balance_score`** (negative relationship — univariate ROC AUC `0.6812`)
5. **`overtime_hours_per_week`** (positive relationship — univariate ROC AUC `0.6643`)
6. **`performance_rating`** (`0.6245`) & **`salary_hike_pct`** (`0.6227`)

*Figures:* [`eda_02_numeric_target_correlation.png`](../../reports/figures/eda_02_numeric_target_correlation.png), [`eda_03_top_numeric_distributions.png`](../../reports/figures/eda_03_top_numeric_distributions.png), [`eda_06_correlation_heatmap.png`](../../reports/figures/eda_06_correlation_heatmap.png)

### 4.2 Strongest Categorical Driver: `work_mode`
Among categorical attributes, **`work_mode`** exhibits a massive >2× spread in attrition rate:

| `work_mode` | Employees | Attrition Rate |
|---|---:|---:|
| **Onsite** | 196,551 | **23.79%** |
| **Hybrid** | 360,070 | **17.11%** |
| **Remote** | 143,068 | **11.26%** |

By contrast, `department` (`17.30%` Engineering to `18.55%` Sales), `education_level` (`17.45%` PhD to `18.09%` High School), `marital_status` (`17.61%` Married to `18.52%` Divorced), and `uses_ai_tools_at_work` (`17.73%` True vs. `17.89%` False) show much narrower marginal spreads—making interaction effects (e.g., `perceived_ai_job_risk * uses_ai_tools_at_work`, `department × job_role`) worth testing explicitly.

*Figures:* [`eda_04_categorical_attrition_rates.png`](../../reports/figures/eda_04_categorical_attrition_rates.png), [`eda_05_job_role_attrition.png`](../../reports/figures/eda_05_job_role_attrition.png)

---

## 5. Adversarial Validation (Train vs. Test Shift Check)

A 3-fold LightGBM classifier trained on `50,000` train vs. `50,000` test rows (`is_test` binary label) achieved:

- **Adversarial Validation ROC AUC = `0.4983`**

**Conclusion:** Train and test are statistically indistinguishable (`AUC ≈ 0.50`). Local **Stratified 5-Fold CV** is a highly reliable proxy for the Kaggle leaderboard.
