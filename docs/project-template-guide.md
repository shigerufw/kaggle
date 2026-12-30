# Project Template & Conventions Guide

Every Kaggle competition or dataset exploration in this repository lives in its own self-contained folder under `projects/<project_slug>/`.

---

## Naming Convention

- Use descriptive `snake_case` folder names under `projects/`:
  - `projects/911_calls_eda/`
  - `projects/bulldozer_price_regression/`
  - `projects/titanic_survival_classification/`
- Avoid spaces, uppercase letters, or special characters in folder and file names.

---

## Standard Project Layout

Copy `projects/_template/` when starting a new project:

```text
projects/<project_slug>/
├── data/
│   ├── raw/            # Git-ignored raw Kaggle downloads (CSV, ZIP, images, etc.)
│   ├── processed/      # Git-ignored cleaned / feature-engineered artifacts
│   ├── sample/         # Optional small tracked sample data for quick offline runs
│   └── output/         # Git-ignored submissions, predictions, trained models, plots
├── docs/               # Project-specific docs (data dictionary, experiment log, notes)
├── notebooks/          # Ordered snake_case notebooks (01_eda.ipynb, 02_baseline.ipynb, ...)
├── src/                # Reusable project-specific Python modules (preprocessing, features, metrics)
├── requirements.txt    # Optional extra dependencies beyond root requirements.txt
└── README.md           # Project overview, dataset instructions, methodology, and results
```

---

## Data Hygiene Rules

1. **Never commit raw Kaggle datasets, large processed files, or model checkpoints.** Keep them in `data/raw/`, `data/processed/`, and `data/output/` (all git-ignored except `.gitkeep`).
2. **Never commit `kaggle.json` or API tokens.**
3. **Document dataset retrieval in the project `README.md`**, including the Kaggle URL or `kaggle competitions download` / `kaggle datasets download` command and expected file placement inside `data/raw/`.
4. **Use relative paths with `pathlib.Path`** (e.g., `Path("../data/raw/train.csv")`) instead of machine-specific absolute paths.

---

## Checklist for Adding a New Project

- [ ] Created from `projects/_template/` on a `feat/<project-slug>` branch from `develop`.
- [ ] Filled out `projects/<project_slug>/README.md` with problem definition, dataset link, setup instructions, and key findings/metrics.
- [ ] Notebooks follow `docs/notebook-template-guide.md` and use zero-padded `snake_case` filenames.
- [ ] Registered the project in both root `README.md` and `projects/README.md`.
- [ ] Opened a Pull Request targeting `develop`.
