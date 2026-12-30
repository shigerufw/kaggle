# 03 — Data Preparation, Interaction Discovery & Feature Selection (CRISP-DM Phase 3)

> **Source Notebook:** [`notebooks/02_data_preparation.ipynb`](../../notebooks/02_data_preparation.ipynb)  
> **Reusable Modules:** [`src/s6e12_attrition/features.py`](../../src/s6e12_attrition/features.py), [`src/s6e12_attrition/preprocessing.py`](../../src/s6e12_attrition/preprocessing.py)  
> **Generated Figures:** [`prep_01_univariate_feature_signal.png`](../../reports/figures/prep_01_univariate_feature_signal.png), [`prep_02_arithmetic_interaction_discovery.png`](../../reports/figures/prep_02_arithmetic_interaction_discovery.png), [`prep_03_feature_ablation_and_pruning.png`](../../reports/figures/prep_03_feature_ablation_and_pruning.png)

---

## 1. Preprocessing Strategy Matrix (Per Model Family)

Informed directly by our Phase 2 EDA (`0` nulls, moderate right skew on 4 columns, informative boundary clamping at `1.0`/`10.0`, 5,446 exact integer `monthly_income` tokens, and 3 pure-noise raw columns), we tailor preprocessing to each model family's inductive bias instead of forcing a one-size-fits-all pipeline:

| Data Aspect | Phase 2 EDA Finding | Linear / Staircase GLM | GBDTs (LightGBM / XGBoost / CatBoost) | PyTorch Neural (ResNet / TabM) |
|---|---|---|---|---|
| **Missing values** | `0` nulls in train & test | `SimpleImputer` inside fold `Pipeline` (safeguard) | Native handling | Median / mode safeguard |
| **Right-skewed numerics** (`monthly_income`, `overtime`, `years_since_promotion`) | Skew `+0.77` to `+1.17` | `log1p` + `StandardScaler` / exact OHE tokens | Raw + selective `log1p(monthly_income)` | `QuantileTransformer(output_distribution='normal')` |
| **Outliers & boundary clamping** (`1.0`/`10.0`, timeline anomalies) | Carry `+8.8` to `−12.5 pp` attrition shift | **Keep** + explicit indicator flags | **Keep** + `n_scores_at_10`, `n_scores_at_1`, `promo_exceeds_tenure_flag` | **Keep** + explicit indicator flags |
| **Categoricals** (6 cols, 3–25 levels) | Exact train/test support match | `OneHotEncoder(handle_unknown='ignore')` | Aligned `pandas.Categorical` (native splits / CatBoost ordered CTRs) | Learned `nn.Embedding` per categorical column |
| **High-cardinality `monthly_income`** (5,446 exact ints) | Strong discrete step-function signal | Sparse OHE exact tokens (`min_frequency=10`) | Inner-10-fold multi-bandwidth OOF TE (`m=5, 20, 100`) + frequency | Exact token embedding + Quantile numeric |
| **Weak / noise variables** (`business_travel_days_per_year`, `uses_ai_tools_at_work`, `education_level`) | Near-zero / negative perm importance; LOFO `+0.00011` to `+0.00020` | Regularized via L2 penalty (`C=0.05`) | **Retire / prune** (`+0.000367` Fold-1 gain in Section 3!) | Regularized via Weight Decay + Dropout |

### Leakage Prevention Rules
- **`id`** is strictly excluded from all feature matrices (`split_features_and_target`).
- **`attrition`** (`"Yes"` / `"No"`) is mapped deterministically to `1` / `0` (`encode_target`).
- All target-dependent transformations (`compute_oof_target_encoding`, `compute_dual_smoothing_te`, `run_staircase_ohe_glm_cv`) are computed **strictly inside each CV training fold** using nested inner-K-fold out-of-fold aggregation — zero validation target leakage.

---

## 2. Systematic Arithmetic Interaction Discovery (`*`, `/`, `-`, `+`)

To answer systematically whether multiplying, dividing, adding, or subtracting columns creates deeper predictive features, we evaluated **600 pairwise arithmetic interactions** across the top 16 numeric variables on Fold 1 (`n_val = 139,938`) using **two complementary lenses**:

1. **Univariate ROC AUC Gain Over Strongest Parent** (`AUC(f(A, B)) − max(AUC(A), AUC(B))`) — identifies composite indices that dramatically boost linear/neural/univariate separation.
2. **Absolute Correlation with Baseline Fold-1 LightGBM Residuals (`y − p_lgbm_v0`)** — identifies diagonal/ratio interactions that axis-aligned decision trees failed to capture.

### 2.1 Top Arithmetic Interactions by Univariate ROC AUC Gain Over Strongest Parent

| Rank | Arithmetic Interaction | Operation | Univariate ROC AUC | Gain Over Parent | Residual Corr (`y − p_lgbm`) |
|---:|---|---|---:|---:|---:|
| 1 | **`performance_rating * salary_hike_pct`** | Multiply | 0.6709 | **`+0.0461`** | `+0.00236` |
| 2 | **`manager_support_score + work_life_balance_score`** | Add | 0.7595 | **`+0.0456`** | `-0.00308` |
| 3 | **`manager_support_score * work_life_balance_score`** | Multiply | 0.7590 | **`+0.0451`** | `-0.00274` |
| 4 | **`overtime_hours_per_week - salary_hike_pct`** | Subtract | 0.6987 | **`+0.0344`** | `-0.00349` |
| 5 | **`burnout_score - engagement_score`** | Subtract | **0.8122** | **`+0.0334`** | `+0.00024` |
| 6 | `engagement_score / (burnout_score + 0.5)` | Divide | 0.8110 | `+0.0321` | `-0.00116` |
| 7 | `salary_hike_pct / (overtime_hours_per_week + 0.5)` | Divide | 0.6959 | `+0.0316` | `+0.00010` |
| 8 | `burnout_score / (engagement_score + 0.5)` | Divide | 0.8095 | `+0.0307` | `-0.00049` |
| 9 | **`overtime_hours_per_week / (salary_hike_pct + 0.5)`** | Divide | 0.6941 | **`+0.0298`** | **`-0.00725`** |
| 10 | `work_life_balance_score + performance_rating` | Add | 0.7103 | `+0.0298` | `-0.00039` |

### 2.2 Top Arithmetic Interactions by Residual Correlation with LightGBM `v0_raw`

| Rank | Arithmetic Interaction | Operation | Univariate ROC AUC | Residual Corr (`y − p_lgbm`) |
|---:|---|---|---:|---:|
| 1 | **`job_level / (stock_option_level + 0.5)`** | Divide | 0.5155 | **`-0.00829`** |
| 2 | **`manager_support_score / (salary_hike_pct + 0.5)`** | Divide | 0.5787 | **`-0.00827`** |
| 3 | **`years_at_company / (stock_option_level + 0.5)`** | Divide | 0.5142 | **`-0.00794`** |
| 4 | **`manager_support_score / (stock_option_level + 0.5)`** | Divide | 0.5812 | **`-0.00782`** |
| 5 | `stock_option_level / (monthly_income + 0.5)` | Divide | 0.5043 | `+0.00775` |
| 6 | `performance_rating / (salary_hike_pct + 0.5)` | Divide | 0.5229 | `-0.00759` |
| 7 | `job_level - stock_option_level` | Subtract | 0.5333 | `-0.00755` |
| 8 | `monthly_income / (stock_option_level + 0.5)` | Divide | 0.5129 | `-0.00754` |
| 9 | **`salary_hike_pct * years_since_promotion`** | Multiply | 0.5490 | **`+0.00732`** |
| 10 | `overtime_hours_per_week / (salary_hike_pct + 0.5)` | Divide | 0.6941 | `-0.00725` |

*Figures:* [`prep_01_univariate_feature_signal.png`](../../reports/figures/prep_01_univariate_feature_signal.png), [`prep_02_arithmetic_interaction_discovery.png`](../../reports/figures/prep_02_arithmetic_interaction_discovery.png)

---

## 3. Controlled Feature Engineering & Noise-Pruning Ablation (Critical Finding!)

High univariate AUC or residual correlation does **not** automatically guarantee a GBDT improvement — collinear derived features can dilute `colsample_bytree` and split capacity. We tested six feature configurations head-to-head on Fold-1 LightGBM (`num_leaves=31`, `learning_rate=0.05`, `colsample_bytree=0.8`):

| Feature Set | # Features | Fold-1 ROC AUC | Delta vs. `v0_raw` | Key Takeaway |
|---|---:|---:|---:|---|
| 1. `v0_raw` (27 raw features) | 27 | 0.835128 | `0.000000` | Clean raw baseline |
| 2. `v1_engineered` (all 13 v1 features dumped) | 40 | 0.834853 | `-0.000276` | Blind collinear feature dump hurts GBDT |
| **3. `v0_pruned` (drop 3 pure-noise raw cols)** | **24** | **0.835495** | **`+0.000367`** | **Biggest single jump! Pruning noise sharpens splits** |
| 4. `v4_curated_arith` (raw + 8 validated `*`/`/`/`+`) | 35 | 0.834852 | `-0.000276` | Collinear ratios still dilute LightGBM splits |
| 5. `v4_arith` + generator/anomaly flags | 66 | 0.834892 | `-0.000236` | Generator flags partially offset ratio dilution |
| 6. `v4_arith` + flags + drop 3 noise cols | 63 | 0.834973 | `-0.000156` | Noise pruning still adds `+0.000081` even on 66 cols |

### Crucial Modeling Lesson Learned
1. **Noise Pruning Wins Big on GBDTs (`+0.000367` Fold-1 AUC):** Simply retiring the 3 pure-noise raw variables (`business_travel_days_per_year`, `uses_ai_tools_at_work`, `education_level`) lifted LightGBM Fold-1 AUC from `0.835128` to **`0.835495`**.
2. **Model-Family-Specific Feature Engineering Is Essential:**
   - **For GBDTs (LightGBM / XGBoost):** Avoid dumping collinear arithmetic ratios (`A/B`, `A-B`, `A*B`) — trees already approximate smooth numeric combinations and suffer split dilution. Instead, feed **noise-pruned raw features + high-signal non-collinear representations** (inner-10-fold multi-bandwidth OOF TE on `monthly_income`, unsupervised structural residuals, frequency encodings, and out-of-fold Staircase GLM logits).
   - **For Linear, GAM/EBM, and Neural Models (TabM / MLP):** Explicit arithmetic interactions (`burnout - engagement`, `performance_rating * salary_hike_pct`, `overtime / (salary_hike_pct + 0.5)`, `manager_support + work_life_balance`) *directly* supply non-linear capacity that additive/linear layers lack.

*Figure:* [`reports/figures/prep_03_feature_ablation_and_pruning.png`](../../reports/figures/prep_03_feature_ablation_and_pruning.png)

---

## 4. Leak-Free Multi-Bandwidth Target Encoding & Canonical Stratified 5-Fold CV

- **Multi-Bandwidth Inner-10-Fold OOF TE (`compute_dual_smoothing_te`):** Verified `te_monthly_income_m5`, `te_monthly_income_m20`, and `te_monthly_income_m100` produce **0 NaNs** across train, validation, and test with zero target leakage.
- **Canonical Stratified 5-Fold CV Split** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), shared identically across every MLflow experiment:

| Fold | Train Rows | Valid Rows | Train Positive Rate | Valid Positive Rate |
|---:|---:|---:|---:|---:|
| 1 | 559,751 | 139,938 | 0.17792 | 0.17791 |
| 2 | 559,751 | 139,938 | 0.17792 | 0.17791 |
| 3 | 559,751 | 139,938 | 0.17792 | 0.17792 |
| 4 | 559,751 | 139,938 | 0.17792 | 0.17792 |
| 5 | 559,752 | 139,937 | 0.17792 | 0.17792 |

---

## 5. v5 Preprocessing

> **Modules:** [`hier_encoding.py`](../../src/s6e12_attrition/hier_encoding.py), [`staircase.py`](../../src/s6e12_attrition/staircase.py), [`conditional.py`](../../src/s6e12_attrition/conditional.py)

### 5.1 Hierarchical target encoding (trees and linear models)

v3 encoded only `monthly_income`. v5 encodes all 27 columns and 7 pairs, shrinking in two steps:

```text
rate(bin)   = (leavers in bin + 50 * prior)       / (rows in bin + 50)
rate(value) = (leavers at value + 40 * rate(bin)) / (rows at value + 40)
feature     = log(rate(value) / (1 - rate(value)))
```

A rare value moves toward similar values instead of the overall average. With 4-leaf LightGBM, the encoded and digit features raised fold 1 from `0.836118` to `0.836715`.

### 5.2 Digit features

Each decimal column also provides its integer part and tenths digit, and two flags mark the generator limits from Phase 2.

### 5.3 Leakage fix: nested GLM scores

`staircase_glm_logit` in v3 reused ordinary out-of-fold predictions as a feature. Training rows were scored by GLMs that had seen the validation fold's labels, while validation rows were not. v5 scores training rows with inner folds only.

### 5.4 Field tokens (conditional network)

Each column becomes a category index plus its standardized value. `monthly_income` is grouped in steps of 100. Columns are ordered as in the generator: context first, then overtime and manager support, then burnout, work-life balance and engagement.

### 5.5 Leakage rules added in v5

- Anything fitted with labels is fitted inside the outer training part, with inner folds for training rows.
- Tree counts are fixed in advance. The validation fold never decides when to stop.
- Tests flip every validation label and confirm that no encoded or GLM feature changes.
