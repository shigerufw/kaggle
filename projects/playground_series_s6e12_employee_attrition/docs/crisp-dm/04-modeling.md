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

| Rank | MLflow Run Name | Model Family | Feature Set | Stage | OOF ROC AUC | Fit Time (s) |
|---:|---|---|---|---|---:|---:|
| 1 | **`ebm_v4_ga2m`** | Explainable Boosting Machine (`interpret` GA2M, 25 2D inter.) | `v4_pruned_arith_staircase` | `v4_orthogonal` | **0.836258** | 953.5 |
| 2 | **`lgbm_v3_gen_shallow`** | LightGBM (`leaves=31`, `max_bin=511`) | `v3_gen_struct_staircase` | `v3_tuning` | **0.836153** | 63.6 |
| 3 | **`xgb_v3_gen_d6`** | XGBoost (`hist`, `depth=6`) | `v3_gen_struct_staircase` | `v3_tuning` | **0.836119** | 84.1 |
| 4 | **`xgb_v3_gen_d4`** | XGBoost (`hist`, `depth=4`) | `v3_gen_struct_staircase` | `v3_tuning` | **0.836115** | 118.5 |
| 5 | **`lgbm_v3_extratrees`** | LightGBM (`extra_trees=True`) | `v3_gen_struct_staircase` | `v3_tuning` | **0.836029** | 92.3 |
| 6 | **`catboost_v3_dual_ctr`** | CatBoost (`depth=6`, dual string CTRs) | `v3_dual_ctr` | `v3_tuning` | **0.835976** | 880.4 |
| 7 | **`catboost_v2_raw_d7`** | CatBoost (`depth=7`) | `v0_raw` | `v2_tuning` | **0.835706** | 650.7 |
| 8 | **`xgb_v2_te_freq`** | XGBoost (`hist`, `max_bin=512`) | `v2_te_freq` | `v2_tuning` | **0.835546** | 143.6 |
| 9 | **`catboost_v1_engineered`** | CatBoost (`depth=6`) | `v1_engineered` | `feature_exp` | **0.835534** | 538.7 |
| 10 | **`xgb_v1_engineered`** | XGBoost (`hist`) | `v1_engineered` | `feature_exp` | **0.835364** | 54.7 |
| 11 | **`lgbm_v2_te_freq`** | LightGBM (`max_bin=511`) | `v2_te_freq` | `v2_tuning` | **0.835323** | 145.6 |
| 12 | **`staircase_ohe_glm_v3`** | Sparse OHE Staircase GLM | `v3_staircase_tokens` | `v3_staircase` | **0.835321** | 35.0 |
| 13 | **`lgbm_v0_raw`** | LightGBM | `v0_raw` | `baseline` | **0.835083** | 34.6 |
| 14 | **`pytorch_tabm_v3`** | PyTorch TabM Multi-Head ResNet (MPS) | `v3_discrete_tokens_gen` | `deep_learning` | **0.835072** | 710.9 |
| 15 | **`lgbm_v1_engineered`** | LightGBM | `v1_engineered` | `feature_exp` | **0.834611** | 43.0 |
| 16 | **`pytorch_resnet_v2`** | PyTorch Tabular ResNet (MPS) | `v2_freq_group` | `deep_learning` | **0.833186** | 222.4 |
| 17 | **`logreg_v0_raw`** | Logistic Regression | `v0_raw` | `baseline` | **0.831048** | 15.7 |

---

## 3. Key Modeling Insights

1. **Strong linear baseline:** Even a simple scaled + OHE Logistic Regression reaches **`0.83105`** OOF ROC AUC in 15.7s, confirming strong monotonic/additive signal in the underlying HR scores.
2. **Controlled ablation value:** Adding all 13 engineered features **reduced** LightGBM OOF ROC AUC slightly (`0.83508` → `0.83461`, `-0.00047`)—likely due to higher-cardinality `dept_x_role` (200 combinations) and collinear ratio features splitting tree capacity. This motivates selective feature pruning (testing `v0_raw` on CatBoost and XGBoost, and keeping only validated engineered features).
3. **Speed vs. accuracy trade-off:** **XGBoost (`hist`, native categoricals)** achieves `0.83536` in **54.7s** (~10× faster than CatBoost's 538.7s for `0.83553`), making XGBoost and LightGBM ideal candidates for fast Optuna hyperparameter tuning with nested MLflow child runs.
4. **Tight fold stability:** Every model has `cv_roc_auc_std ≈ 0.00040–0.00056`, confirming rock-solid CV reliability across all 5 folds.

---

## 4. v5 Models

> **Notebooks:** [`10`](../../notebooks/10_v5_hierarchical_encoding_models.ipynb), [`11`](../../notebooks/11_v5_nested_glm_and_honest_stopping.ipynb), [`12`](../../notebooks/12_v5_conditional_likelihood_network.ipynb), [`13`](../../notebooks/13_v5_nested_evidence_networks.ipynb), [`14`](../../notebooks/14_v5_evidence_fusion_models.ipynb)

All v5 models use the same five folds, fixed tree counts or epochs, and no validation scores during training. Every run is in MLflow with its out-of-fold and test predictions.

| MLflow run | Model | Features | OOF ROC AUC | In final ensemble |
|---|---|---|---:|---|
| **`lgbm_v5_hier`** | LightGBM, 4 leaves, 3 seeds | Hierarchical encoding | **0.836773** | Yes |
| `lgbm_v5_fusion` | LightGBM, 4 leaves, 2 seeds | Encoding + network evidence | 0.836654 | No |
| `xgb_v5_hier_d3` | XGBoost, depth 3 | Hierarchical encoding | 0.836612 | Yes |
| `xgb_v5_fusion` | XGBoost, depth 3 | Encoding + network evidence | 0.836577 | No |
| `cat_v5_hier_d4` | CatBoost, depth 4 | Hierarchical encoding | 0.836537 | Yes |
| `xgb_v5_nested_d4` | XGBoost, depth 4 | v3 features, nested GLM | 0.836505 | Yes |
| `lgbm_v5_nested` | LightGBM, 31 leaves | v3 features, nested GLM | 0.836476 | Yes |
| `ridge_v5_fusion` | Ridge logistic regression | Encoding + network evidence | 0.835966 | No |
| `condnet_v5_llr` | Conditional network, weighted evidence | Field tokens | 0.834451 | Yes |
| `condnet_v5_sum` | Conditional network, summed evidence | Field tokens | 0.834348 | Yes |

`lgbm_v5_hier` alone beats the whole 17-model v4 ensemble (`0.836719` with the same stacker).

### 4.1 Round 1: hierarchical encoding
Encoding every column and using very small trees gave the largest gain. On fold 1, 4 leaves scored `0.836715`, 8 leaves `0.836536` and 31 leaves `0.836329`.

### 4.2 Experiment 1: nested GLM and honest stopping
Repairing the leaky GLM feature and stopping on an inner holdout raised both retrained models on all five folds: LightGBM `0.836153 -> 0.836476`, XGBoost `0.836115 -> 0.836505`.

### 4.3 Experiment 2: conditional-likelihood network
A small causal transformer learns how each column depends on earlier columns and on attrition. It is pretrained for six epochs on all train and test rows with labels hidden, then fine-tuned for three epochs per fold. It is weaker alone but adds `+0.00006` to the stack because its errors differ from those of trees.

### 4.4 Experiment 3: evidence fusion (not adopted)
Trees and a linear model received the network's per-column evidence, produced by ten extra networks so that it stayed leak-free. The gain was `+0.000019`, just under the `+0.00002` rule set beforehand, so these models were left out.

*Figures:* [`model_03_v5_single_models.png`](../../reports/figures/model_03_v5_single_models.png), [`model_04_v5_conditional_evidence.png`](../../reports/figures/model_04_v5_conditional_evidence.png)

---

## 5. v6: Does Handling the Data Differently Help?

> **Notebook:** [`16_v6_split_number_network_colab.ipynb`](../../notebooks/16_v6_split_number_network_colab.ipynb), which trains on Google Colab, and [`17_v6_ensemble_and_submission.ipynb`](../../notebooks/17_v6_ensemble_and_submission.ipynb), which checks the results

### 5.1 Trees: no treatment gave a real gain
Each treatment was tested on the same 4-leaf LightGBM (one seed per run, all five folds). The best three were repeated on three seeds.

| Treatment | Change in OOF AUC | Seeds |
|---|---:|---:|
| Value frequency | `+0.000017` | 3 |
| Heavier shrinkage (`m_value=200`) | `+0.000015` | 3 |
| Overlapping bin sizes | `-0.000005` | 3 |
| The three above together | `-0.000009` | 3 |
| Drop three weak columns | `-0.000027` | 1 |
| Residuals from the generator equations | `-0.000060` | 1 |
| Lighter shrinkage (`m_value=10`) | `-0.000092` | 1 |
| Encode last digits | `-0.000103` | 1 |
| Encode 78 pairs of the top columns | `-0.000566` | 1 |

The seed alone moves the score by up to `0.00009`, so none of these is adopted. Two related checks also found nothing: a scan of the v5 ensemble's errors over every column and all 351 column pairs, and neighbour smoothing (tested on 20,480 rows).

### 5.2 Network: splitting numbers into digits helps
The v5 network treated each value, such as `7.6`, as its own token plus a rough size. `split_number_tokens` splits it into `7` and `6` without losing information, so similar values share what is learned.

| | v5 network | Split numbers (one column order) |
|---|---:|---:|
| Summed evidence, OOF AUC | 0.834348 | **0.835751** |
| Weighted evidence, OOF AUC | 0.834451 | **0.835952** |

Added to the v5 ensemble (penalty 30), it raises OOF AUC from `0.837049` to **`0.837199`**, with 5/5 folds up under both stacking seeds. These figures use only the first column order.

**Six column orders.** Colab trained five more. Each order makes different mistakes, so the average beats every single one:

| Order added | Alone, OOF AUC | Average so far |
|---|---:|---:|
| `fwd` | 0.835750 | 0.835750 |
| `rev` | 0.835784 | 0.836584 |
| `s1` | 0.835514 | 0.836723 |
| `s2` | 0.835625 | 0.836794 |
| `s3` | 0.835586 | 0.836850 |
| `s4` | 0.835427 | **0.836859** |

The average is now our best single model, ahead of `lgbm_v5_hier` (`0.836773`). The sixth order added only `0.000009`, so more orders of this same network would add little.

*Figure:* [`model_06_v6_column_orders.png`](../../reports/figures/model_06_v6_column_orders.png)

### 5.3 Averaging
Training on all rows does not beat averaging the five fold models: the average won on all four folds tested. Ten LightGBMs with different encoding splits beat five sharing one split by roughly `0.00007` per fold.
