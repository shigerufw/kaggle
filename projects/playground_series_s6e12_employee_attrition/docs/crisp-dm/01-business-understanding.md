# 01 — Business Understanding

## Competition Objective
- **Competition:** [Kaggle Playground Series — Season 6, Episode 12](https://www.kaggle.com/competitions/playground-series-s6e12/overview)
- **Goal:** Predict the probability that an employee will undergo attrition (leave the company).
- **Task Type:** Binary classification (`0` = retained, `1` = attrition).
- **Primary Evaluation Metric:** **ROC AUC** (Area Under the Receiver Operating Characteristic Curve).

## Analytical Questions
1. Which employee demographics, job roles, compensation, and satisfaction attributes are the strongest drivers of attrition?
2. Does the synthetic Playground dataset exhibit subtle distribution artifacts, missingness patterns, or non-linear interactions compared to standard HR datasets?
3. How much ROC AUC gain comes from disciplined feature engineering vs. model diversity (LightGBM, XGBoost, CatBoost, linear/neural baselines) and out-of-fold (OOF) ensembling?

## Success Criteria
- Leak-free **Stratified K-Fold CV** setup that mirrors the leaderboard ROC AUC.
- Every experiment (model family, feature set, preprocessing variant, hyperparameters) logged reproducibly in **MLflow**.
- Clean, unit-tested reusable Python package under `src/s6e12_attrition/`.
