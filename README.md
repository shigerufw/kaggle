# Kaggle — Data Science & Machine Learning Projects

A structured, multi-project repository for **Kaggle competitions and dataset explorations** in Python.

Unlike a single-topic curriculum, each Kaggle competition or dataset lives in its own self-contained project folder under [`projects/`](projects/README.md) with dedicated `data/`, `docs/`, `notebooks/`, `src/`, and `README.md`.

---

## Projects Index

See [`projects/README.md`](projects/README.md) for full details and status.

| Project | Directory | Task Type | Dataset / Competition |
|---|---|---|---|
| **911 Calls Exploration** | [`projects/911_calls_eda/`](projects/911_calls_eda/README.md) | Exploratory Data Analysis (EDA) | [Emergency - 911 Calls (Montgomery County, PA)](https://www.kaggle.com/datasets/mchirico/montcoalert) |
| **Bulldozer Price Regression** | [`projects/bulldozer_price_regression/`](projects/bulldozer_price_regression/README.md) | Tabular Time-Series Regression (ML) | [Blue Book for Bulldozers](https://www.kaggle.com/c/bluebook-for-bulldozers) |
| **Playground Series S6E12 — Employee Attrition** | [`projects/playground_series_s6e12_employee_attrition/`](projects/playground_series_s6e12_employee_attrition/README.md) | Binary Classification (ROC AUC) | [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12/overview) |

---

## Repository Folder Structure

```text
kaggle/
├── docs/
│   ├── git-workflow.md                         # Branching & Pull Request workflow (master / develop / feature)
│   ├── project-template-guide.md               # Standard structure & conventions for every Kaggle project
│   └── notebook-template-guide.md              # Standard anatomy for EDA & ML notebooks
├── projects/
│   ├── _template/                              # Copy this scaffold when starting a new Kaggle project
│   │   ├── data/
│   │   │   ├── raw/                            # Git-ignored original Kaggle downloads (CSV, ZIP, etc.)
│   │   │   ├── processed/                      # Git-ignored cleaned / feature-engineered datasets
│   │   │   ├── sample/                         # Optional small tracked sample data for quick offline runs
│   │   │   └── output/                         # Git-ignored predictions, submissions, plots, trained models
│   │   ├── docs/                               # Project-specific notes, data dictionary, experiment logs
│   │   ├── notebooks/                          # Ordered snake_case Jupyter notebooks (01_eda.ipynb, etc.)
│   │   ├── src/                                # Reusable project-specific Python modules (features, eval, etc.)
│   │   ├── requirements.txt                    # Optional project-specific extra dependencies
│   │   └── README.md                           # Problem statement, dataset setup, methodology, and results
│   ├── 911_calls_eda/                          # Emergency 911 calls exploratory data analysis
│   ├── bulldozer_price_regression/             # Blue Book for Bulldozers sale-price regression ML
│   ├── playground_series_s6e12_employee_attrition/ # Playground Series S6E12 binary classification
│   └── README.md                               # Portfolio index of all projects
├── .gitignore
├── requirements.txt                            # Shared base Python data science & ML environment
└── README.md
```

---

## Quickstart

### 1. Create a Virtual Environment & Install Base Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Or with `uv`: `uv venv && source .venv/bin/activate && uv pip install -r requirements.txt`.)*

If a specific project defines additional dependencies in `projects/<project_name>/requirements.txt`, install them on top of the base environment:
```bash
pip install -r projects/<project_name>/requirements.txt
```

### 2. Launch JupyterLab
```bash
jupyter lab
```
Open any project notebook under `projects/<project_name>/notebooks/` and follow the dataset download instructions in that project's `README.md`.

### 3. Start a New Kaggle Project
Copy `projects/_template/` to a new `snake_case` directory under `projects/` (see [`docs/project-template-guide.md`](docs/project-template-guide.md)):
```bash
cp -r projects/_template projects/<new_project_slug>
```
Then update `projects/<new_project_slug>/README.md`, add your notebooks/code, and register the new project in `README.md` and `projects/README.md`.

---

## Git Workflow

This repository follows a two-branch model documented in [`docs/git-workflow.md`](docs/git-workflow.md):

- **`master`** — Stable, verified branch (last released state).
- **`develop`** — Active development & integration branch.
- **Feature branches** — Always branched from `develop` (`feat/`, `fix/`, `docs/`, `chore/`) and merged back into `develop` via Pull Request. Once everything in `develop` is verified, open a Pull Request from `develop` into `master`.
