# Kaggle Projects Index

Each folder under `projects/` is a self-contained Kaggle competition or dataset project with its own `data/`, `docs/`, `notebooks/`, `src/`, and `README.md`.

---

## Active & Completed Projects

| Project | Folder | Task Type | Primary Notebook(s) | Dataset / Competition |
|---|---|---|---|---|
| **911 Calls Exploration** | [`911_calls_eda/`](911_calls_eda/README.md) | Exploratory Data Analysis (EDA) | [`01_911_calls_exploration.ipynb`](911_calls_eda/notebooks/01_911_calls_exploration.ipynb) | [Emergency - 911 Calls](https://www.kaggle.com/datasets/mchirico/montcoalert) |
| **Bulldozer Price Regression** | [`bulldozer_price_regression/`](bulldozer_price_regression/README.md) | Tabular Time-Series Regression | [`01_bulldozer_price_regression.ipynb`](bulldozer_price_regression/notebooks/01_bulldozer_price_regression.ipynb) | [Blue Book for Bulldozers](https://www.kaggle.com/c/bluebook-for-bulldozers) |
| **Playground Series S6E12 — Employee Attrition** | [`playground_series_s6e12_employee_attrition/`](playground_series_s6e12_employee_attrition/README.md) | Binary Classification (ROC AUC) | *In progress* | [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12/overview) |

---

## Starting a New Project

Use [`_template/`](_template/README.md) as the starting scaffold for every new Kaggle project:

```bash
cp -r projects/_template projects/<new_project_slug>
```

See [`docs/project-template-guide.md`](../docs/project-template-guide.md) for naming, data hygiene, and PR guidelines.
