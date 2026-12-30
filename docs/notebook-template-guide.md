# Notebook Template & Authoring Guide

Notebooks inside each project's `notebooks/` directory should follow a clear, reproducible structure so analyses and modeling pipelines are easy to read, audit, and re-run.

---

## Naming Convention

- Use zero-padded two-digit prefixes and `snake_case`:
  - `projects/<project_slug>/notebooks/01_exploratory_data_analysis.ipynb`
  - `projects/<project_slug>/notebooks/02_baseline_model.ipynb`
  - `projects/<project_slug>/notebooks/03_feature_engineering_and_tuning.ipynb`
- Avoid spaces, accents, or uppercase letters in filenames.

---

## Recommended Notebook Sections

1. **Title & Problem Definition (Markdown)**
   - Goal, business/competition context, target variable, evaluation metric, and link to the Kaggle dataset/competition.
2. **Setup & Data Loading (Code)**
   - Imports, plotting defaults, explicit random seed (`RANDOM_STATE = 42`), and relative `pathlib.Path` references to `../data/raw/` or `../data/sample/`.
3. **Exploratory Data Analysis (Markdown + Code)**
   - Shape, schema, missing values, target distribution, temporal/group structure, and labeled visualizations.
4. **Data Preparation & Feature Engineering (Markdown + Code)**
   - Leak-free preprocessing, train/validation split strategy (respecting time or groups when applicable), and reusable helpers moved to `../src/` once stable.
5. **Modeling, Evaluation & Error Analysis (Markdown + Code)**
   - Baseline first, then iterative improvements tracked against the competition metric, plus feature importance and error analysis.
6. **Key Takeaways & Next Steps (Markdown)**
   - Concise summary of findings, validation scores, and ideas for the next iteration.

---

## Execution & Quality Checklist

Before committing any notebook:
- [ ] Uses relative `pathlib.Path` paths (no machine-specific absolute paths).
- [ ] Uses explicit random seeds for splits, sampling, and models.
- [ ] Avoids data leakage between train and validation/test sets.
- [ ] Follows PEP 8 (clean variable names, no unused imports).
- [ ] Executes cleanly top-to-bottom (`Restart & Run All`) when the expected dataset is present.
