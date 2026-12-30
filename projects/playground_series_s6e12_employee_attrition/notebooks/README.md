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
