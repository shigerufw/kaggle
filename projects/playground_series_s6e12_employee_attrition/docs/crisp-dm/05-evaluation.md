# 05 — Evaluation

> *To be populated alongside `notebooks/04_evaluation_and_error_analysis.ipynb` and `src/s6e12_attrition/evaluation.py`.*

## Evaluation Checklist
- [ ] Compare all MLflow runs by `oof_roc_auc` and `cv_roc_auc_std`
- [ ] ROC curve, Precision-Recall curve, and probability calibration check
- [ ] Subgroup error analysis (department, tenure, income brackets, etc.)
- [ ] Permutation / SHAP feature importance audit
- [ ] Correlation matrix of OOF predictions across model families (for ensemble diversity)
