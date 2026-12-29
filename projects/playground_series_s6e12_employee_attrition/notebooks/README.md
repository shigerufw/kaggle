# Notebooks — Playground Series S6E12 (CRISP-DM + MLflow)

Notebooks in this folder follow the CRISP-DM lifecycle and delegate reusable logic to `src/s6e12_attrition/`. All model training, tuning, and ensembling runs are tracked in **MLflow**.

| # | Notebook | CRISP-DM Phase |
|---|---|---|
| 01 | [`01_data_understanding.ipynb`](01_data_understanding.ipynb) | Data Understanding, EDA & Adversarial Validation |
| 02 | [`02_data_preparation.ipynb`](02_data_preparation.ipynb) | Preprocessing, Leakage Audit & Domain Feature Engineering |
| 03 | [`03_modeling_mlflow.ipynb`](03_modeling_mlflow.ipynb) | Stratified 5-Fold Benchmarks (LogReg, LightGBM, XGBoost, CatBoost) & Optuna in MLflow |
| 04 | [`04_evaluation_and_error_analysis.ipynb`](04_evaluation_and_error_analysis.ipynb) | OOF ROC-AUC, PR-AUC, Calibration, Subgroup Audit & OOF Diversity |
| 05 | [`05_ensembling_and_submission.ipynb`](05_ensembling_and_submission.ipynb) | OOF Blending/SLSQP Optimization (logged to MLflow) & Validated Submission Export |
