# 06 — Submission & Deployment

> *To be populated alongside `notebooks/05_ensembling_and_submission.ipynb` and `src/s6e12_attrition/submission.py`.*

## Submission Validation Checklist
- [ ] Exact row count matches `test.csv` and `sample_submission.csv`
- [ ] Exact column names and ID alignment
- [ ] No `NaN`, `inf`, or out-of-range probabilities (`[0, 1]`)
- [ ] Prediction distribution matches OOF probability distribution
- [ ] Final submission CSV saved to `data/output/` and linked to its MLflow `run_id`
