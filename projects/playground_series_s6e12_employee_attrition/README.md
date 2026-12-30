# Playground Series S6E12 — Predicting Employee Attrition

> **Kaggle Competition:** [Playground Series - Season 6, Episode 12 (`playground-series-s6e12`)](https://www.kaggle.com/competitions/playground-series-s6e12/overview)  
> **Methodology:** CRISP-DM (modeled after [`shigerufw/stackoverflow_survey`](https://github.com/shigerufw/stackoverflow_survey))  
> **Experiment Tracking:** **MLflow** (local SQLite backend + artifact store)  
> **Task Type:** Binary Classification (Tabular ML)  
> **Evaluation Metric:** **ROC AUC** (Area Under the Receiver Operating Characteristic Curve)

> **Current result (v6):** OOF ROC AUC **0.837266** with 19 of our own models, not submitted yet. Best public score so far: **0.83845** (v5). Details in [06 - Submission](docs/crisp-dm/06-submission-and-deployment.md#5-v6-ensemble-and-submission-current).

---

## 1. Problem Definition

Predict the probability that an employee will undergo attrition (leave the company) using a synthetic tabular HR analytics dataset generated for Kaggle's Playground Series Season 6, Episode 12. All modeling experiments, cross-validation metrics, hyperparameters, feature-importance plots, and trained artifacts are tracked systematically with **MLflow**.

---

## 2. Project Structure (CRISP-DM + MLflow)

```text
playground_series_s6e12_employee_attrition/
├── data/
│   ├── raw/                  # Original Kaggle CSVs (git-ignored)
│   ├── interim/              # Intermediate cleaned tables (git-ignored)
│   ├── processed/            # Feature-engineered & split datasets (git-ignored)
│   ├── external/             # Optional original HR dataset for augmentation (git-ignored)
│   ├── sample/               # Optional small tracked sample data
│   └── output/               # OOF predictions & Kaggle submission CSVs (git-ignored)
├── docs/
│   └── crisp-dm/             # Phase-by-phase CRISP-DM documentation
│       ├── 01-business-understanding.md
│       ├── 02-data-understanding.md
│       ├── 03-data-preparation.md
│       ├── 04-modeling.md
│       ├── 05-evaluation.md
│       └── 06-submission-and-deployment.md
├── models/                   # Local serialized model artifacts (git-ignored)
├── notebooks/                # Ordered CRISP-DM notebooks importing src/s6e12_attrition
│   └── README.md
├── reports/
│   └── figures/              # Saved publication-quality EDA & evaluation charts
├── src/
│   └── s6e12_attrition/      # Reusable, tested, PEP8-compliant Python package
│       ├── __init__.py
│       ├── config.py         # Canonical paths, seed, CV folds & MLflow configuration
│       ├── data.py           # Dataset loading, schema & missingness inspection
│       ├── features.py       # Leak-free feature engineering & target helpers
│       ├── preprocessing.py  # ColumnTransformer & Stratified K-Fold utilities
│       ├── tracking.py       # MLflow experiment setup, run logging & best-run queries
│       ├── hier_encoding.py  # v5 nested hierarchical target encoding & digit features
│       ├── staircase.py      # Sparse staircase GLM and its nested (leak-free) version
│       ├── conditional.py    # v5 conditional-likelihood network p(record | attrition)
│       ├── neural.py         # PyTorch tabular ResNet / TabM
│       ├── ensembling.py     # Ridge logit stacker, stack gate, hill climbing
│       ├── modeling.py       # Stratified CV runner, GBDT benchmarks & MLflow logging
│       ├── evaluation.py     # ROC-AUC, PR-AUC, calibration & subgroup diagnostics
│       └── submission.py     # Validated Kaggle submission CSV export
├── tests/                    # Pytest unit tests covering src/s6e12_attrition/
│   ├── __init__.py
│   ├── test_config.py
│   └── test_tracking.py
├── pytest.ini                # Pytest configuration (adds src/ to pythonpath)
├── requirements.txt          # MLflow, LightGBM, XGBoost, CatBoost, Optuna, Kaggle CLI
└── README.md
```

---

## 3. Quickstart

### 1. Install Dependencies
From the repository root virtual environment:
```bash
pip install -r ../../requirements.txt
pip install -r requirements.txt
```

### 2. Download the Competition Dataset
```bash
kaggle competitions download -c playground-series-s6e12 -p data/raw/
unzip data/raw/playground-series-s6e12.zip -d data/raw/
```

### 3. Launch the MLflow Tracking UI
Every modeling run logs parameters, per-fold & OOF ROC-AUC, training time, and artifacts into the local SQLite store (`mlflow.db`, git-ignored):
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open `http://127.0.0.1:5000` to compare models, feature sets, and Optuna trials side-by-side.

### 4. Run Unit Tests & Linter
```bash
pytest -v
ruff check src/ tests/
```

---

## 4. CRISP-DM Documentation & Notebooks

| CRISP-DM Phase | Documentation | Notebook |
|---|---|---|
| 1. Business Understanding | [`docs/crisp-dm/01-business-understanding.md`](docs/crisp-dm/01-business-understanding.md) | — |
| 2. Data Understanding | [`docs/crisp-dm/02-data-understanding.md`](docs/crisp-dm/02-data-understanding.md) | [`notebooks/01_data_understanding.ipynb`](notebooks/01_data_understanding.ipynb) |
| 3. Data Preparation | [`docs/crisp-dm/03-data-preparation.md`](docs/crisp-dm/03-data-preparation.md) | [`notebooks/02_data_preparation.ipynb`](notebooks/02_data_preparation.ipynb) |
| 4. Modeling (MLflow) | [`docs/crisp-dm/04-modeling.md`](docs/crisp-dm/04-modeling.md) | [`notebooks/03_modeling_mlflow.ipynb`](notebooks/03_modeling_mlflow.ipynb) |
| 5. Evaluation | [`docs/crisp-dm/05-evaluation.md`](docs/crisp-dm/05-evaluation.md) | [`notebooks/04_evaluation_and_error_analysis.ipynb`](notebooks/04_evaluation_and_error_analysis.ipynb) |
| 6. Submission & Deployment | [`docs/crisp-dm/06-submission-and-deployment.md`](docs/crisp-dm/06-submission-and-deployment.md) | [`notebooks/05_ensembling_and_submission.ipynb`](notebooks/05_ensembling_and_submission.ipynb) |

The v5 experiments are in notebooks 09-15, and v6 is in 16-17. See the [notebook index](notebooks/README.md) for the run order.
