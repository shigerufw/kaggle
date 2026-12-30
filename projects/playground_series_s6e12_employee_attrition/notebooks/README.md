# Notebooks — Playground Series S6E12 (CRISP-DM + MLflow)

Notebooks in this folder follow the CRISP-DM lifecycle and delegate reusable logic to `src/s6e12_attrition/`. All model training, deep learning, tuning, and ensembling runs are tracked in **MLflow**.

| # | Notebook | CRISP-DM Phase / Focus |
|---|---|---|
| 01 | [`01_data_understanding.ipynb`](01_data_understanding.ipynb) | Data Understanding, EDA & Adversarial Validation |
| 02 | [`02_data_preparation.ipynb`](02_data_preparation.ipynb) | Preprocessing, Leakage Audit & Domain Feature Engineering |
| 03 | [`03_modeling_mlflow.ipynb`](03_modeling_mlflow.ipynb) | v1 Stratified 5-Fold Benchmarks (LogReg, LightGBM, XGBoost, CatBoost) in MLflow |
| 04 | [`04_evaluation_and_error_analysis.ipynb`](04_evaluation_and_error_analysis.ipynb) | OOF ROC-AUC, PR-AUC, Calibration, Subgroup Audit & OOF Diversity |
| 05 | [`05_ensembling_and_submission.ipynb`](05_ensembling_and_submission.ipynb) | AUC Hill-Climbing, Logit & Shallow GBDT Level-2 Meta-Stacking (MLflow) & Submission Export |
| 06 | [`06_pytorch_neural_network.ipynb`](06_pytorch_neural_network.ipynb) | PyTorch TabM Multi-Head ResNet (Discrete + Periodic Embeddings, SWA, MPS) in MLflow |
| 07 | [`07_v2_gbdt_tuning_and_te.ipynb`](07_v2_gbdt_tuning_and_te.ipynb) | v2 Frequency + Group + Leak-Free OOF Target Encoding & Tuned GBDTs in MLflow |
| 08 | [`08_v3_staircase_and_structural_models.ipynb`](08_v3_staircase_and_structural_models.ipynb) | v3 Staircase OHE-GLM, Structural Residuals, Generator Fingerprints, Dual-CTR CatBoost & Diverse GBDTs |
| 09 | [`09_v5_signal_audit.ipynb`](09_v5_signal_audit.ipynb) | v5 data exploration: score noise, headroom, generator equations, and re-tests of earlier claims |
| 10 | [`10_v5_hierarchical_encoding_models.ipynb`](10_v5_hierarchical_encoding_models.ipynb) | v5 hierarchical encoding of every column; shallow LightGBM, XGBoost and CatBoost |
| 11 | [`11_v5_nested_glm_and_honest_stopping.ipynb`](11_v5_nested_glm_and_honest_stopping.ipynb) | Experiment 1: repair the GLM leakage and validation-fold early stopping |
| 12 | [`12_v5_conditional_likelihood_network.ipynb`](12_v5_conditional_likelihood_network.ipynb) | Experiment 2: PyTorch network for p(record given attrition), pretrained without labels |
| 13 | [`13_v5_nested_evidence_networks.ipynb`](13_v5_nested_evidence_networks.ipynb) | Experiment 3, part 1: ten networks that produce leak-free per-column evidence |
| 14 | [`14_v5_evidence_fusion_models.ipynb`](14_v5_evidence_fusion_models.ipynb) | Experiment 3, part 2: linear and tree models on encodings + network evidence |
| 15 | [`15_v5_ensemble_and_submission.ipynb`](15_v5_ensemble_and_submission.ipynb) | v5 ridge ensemble, checks, MLflow logging and `submission_ensemble.csv` |
| 16 | [`16_v6_split_number_network_colab.ipynb`](16_v6_split_number_network_colab.ipynb) | v6 split-number network, **run on Google Colab**: trains more column orders, builds the ensemble and exports a Kaggle CSV plus results for the local project |
| 17 | [`17_v6_ensemble_and_submission.ipynb`](17_v6_ensemble_and_submission.ipynb) | Checks the Colab results, then builds the v6 ensemble, MLflow runs and `submission_ensemble.csv` |

**v5 run order:** 10, 11, 12, 13, 14, 15 (09 is independent). **v6:** run 16 on Colab, copy its `colab_output` files into `data/colab/results/`, then run 17. Keep PyTorch and LightGBM/XGBoost training in separate notebooks: on macOS, using both in one process crashes the kernel.

Notebook 09 needs the [original dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) saved as `data/external/employee_attrition_hr_2026.csv`.
