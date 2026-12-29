# 03 — Data Preparation & Feature Engineering (CRISP-DM Phase 3)

> **Source Notebook:** [`notebooks/02_data_preparation.ipynb`](../../notebooks/02_data_preparation.ipynb)  
> **Reusable Modules:** [`src/s6e12_attrition/features.py`](../../src/s6e12_attrition/features.py), [`src/s6e12_attrition/preprocessing.py`](../../src/s6e12_attrition/preprocessing.py)  
> **Generated Figure:** [`reports/figures/prep_01_univariate_feature_signal.png`](../../reports/figures/prep_01_univariate_feature_signal.png)

---

## 1. Leakage Audit & Target Encoding

- **`id`** is strictly excluded from all feature matrices (`split_features_and_target`).
- **`attrition`** (`"Yes"` / `"No"`) is mapped deterministically to binary integer `1` / `0` (`encode_target`).
- All feature engineering in `engineer_features()` is **purely row-wise and deterministic** (zero cross-row aggregation), preventing train/validation fold leakage.
- For linear models (`LogisticRegression`), `SimpleImputer` + `StandardScaler` + `OneHotEncoder` are wrapped inside a `sklearn.pipeline.Pipeline` fit strictly on each CV training fold.
- For tree-based models (`LightGBM`, `XGBoost`, `CatBoost`), all 7 categorical columns are aligned across train/test and cast to native categoricals (`cast_categoricals_for_gbdt`), avoiding high-dimensional sparse one-hot expansion on 699,689 rows.

---

## 2. Feature Engineering (`v0_raw` → `v1_engineered`)

`engineer_features()` expands the feature space from **27 raw features** to **40 features (`+13` engineered)** with **0 NaNs introduced**:

| Engineered Feature | Formula / Definition | Domain Intuition |
|---|---|---|
| `burnout_minus_engagement` | `burnout_score - engagement_score` | Net psychological strain vs. engagement gap |
| `burnout_to_wlb_ratio` | `burnout_score / (work_life_balance_score + 0.5)` | Burnout amplified by poor work-life balance |
| `support_x_engagement` | `manager_support_score * engagement_score` | Protective retention buffer |
| `workload_index` | `overtime_hours_per_week + commute_minutes/60 + business_travel_days_per_year/12` | Composite weekly time-drain proxy |
| `income_per_job_level` | `monthly_income / (job_level + 1e-6)` | Relative compensation within seniority band |
| `log_monthly_income` | `log1p(monthly_income)` | Log-scaled pay for linear & interaction stability |
| `tenure_ratio` | `years_at_company / (total_working_years + 0.5)` | Career share spent at current employer |
| `prior_working_years` | `max(0, total_working_years - years_at_company)` | External career experience |
| `avg_years_per_prior_company` | `prior_working_years / (num_prior_companies + 1)` | Historical job-hopping tendency |
| `promotion_stagnation_ratio` | `years_since_promotion / (years_at_company + 0.5)` | Fraction of tenure without promotion |
| `ai_risk_x_uses_ai` | `perceived_ai_job_risk * int(uses_ai_tools_at_work)` | AI displacement anxiety among active AI users |
| `review_per_perf_rating` | `last_review_score / (performance_rating + 1e-6)` | Calibration gap between review score and rating |
| `dept_x_role` | `department + "__" + job_role` | High-resolution organizational role interaction |

---

## 3. Univariate Signal Audit (Top 15 Features)

Engineered features immediately climb to the top of the univariate ROC AUC ranking—led by **`burnout_minus_engagement` (`0.8126` ROC AUC)**, which outperforms the strongest individual raw feature (`engagement_score`, `0.7785`) by **`+0.0341` ROC AUC**:

| Rank | Feature | Symmetric Univariate ROC AUC | Direction | Group |
|---:|---|---:|:---:|---|
| 1 | **`burnout_minus_engagement`** | **0.8126** | `+` | **engineered** |
| 2 | `engagement_score` | 0.7785 | `-` | raw |
| 3 | `burnout_score` | 0.7784 | `+` | raw |
| 4 | **`burnout_to_wlb_ratio`** | **0.7719** | `+` | **engineered** |
| 5 | **`support_x_engagement`** | **0.7660** | `-` | **engineered** |
| 6 | `manager_support_score` | 0.7136 | `-` | raw |
| 7 | `work_life_balance_score` | 0.6812 | `-` | raw |
| 8 | **`workload_index`** | **0.6658** | `+` | **engineered** |
| 9 | `overtime_hours_per_week` | 0.6643 | `+` | raw |
| 10 | `performance_rating` | 0.6245 | `-` | raw |
| 11 | `salary_hike_pct` | 0.6227 | `-` | raw |
| 12 | **`promotion_stagnation_ratio`** | **0.5916** | `+` | **engineered** |
| 13 | **`review_per_perf_rating`** | **0.5886** | `+` | **engineered** |
| 14 | `years_since_promotion` | 0.5859 | `+` | raw |
| 15 | `perceived_ai_job_risk` | 0.5785 | `+` | raw |

---

## 4. Canonical Stratified 5-Fold CV Split

Shared across every MLflow run (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):

| Fold | Train Rows | Valid Rows | Train Positive Rate | Valid Positive Rate |
|---:|---:|---:|---:|---:|
| 1 | 559,751 | 139,938 | 0.17792 | 0.17791 |
| 2 | 559,751 | 139,938 | 0.17792 | 0.17791 |
| 3 | 559,751 | 139,938 | 0.17792 | 0.17792 |
| 4 | 559,751 | 139,938 | 0.17792 | 0.17792 |
| 5 | 559,752 | 139,937 | 0.17792 | 0.17792 |
