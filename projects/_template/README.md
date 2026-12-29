# <Project Title>

> **Kaggle Source:** [<Dataset or Competition Name>](https://www.kaggle.com/)  
> **Task Type:** EDA / Classification / Regression / NLP / Computer Vision  
> **Evaluation Metric:** `<e.g., RMSE, RMSLE, ROC-AUC, F1, or N/A for EDA>`

---

## 1. Problem Definition

Describe the objective, business/competition context, target variable, and constraints.

---

## 2. Dataset Setup

Download the dataset from Kaggle and place the raw files in `data/raw/` (git-ignored):

```bash
# Example using the Kaggle CLI:
# kaggle competitions download -c <competition-slug> -p data/raw/
# unzip data/raw/<competition-slug>.zip -d data/raw/
```

---

## 3. Project Structure

```text
<project_slug>/
├── data/
│   ├── raw/            # Raw Kaggle files (git-ignored)
│   ├── processed/      # Cleaned / engineered datasets (git-ignored)
│   ├── sample/         # Optional small tracked sample data
│   └── output/         # Submissions, predictions, plots, models (git-ignored)
├── docs/               # Data dictionary, experiment notes, references
├── notebooks/          # Ordered snake_case notebooks
├── src/                # Project-specific reusable Python modules
├── requirements.txt    # Optional extra dependencies beyond repo root
└── README.md
```

---

## 4. Notebooks & Methodology

| Notebook | Description |
|---|---|
| `notebooks/01_eda.ipynb` | Exploratory data analysis and data quality checks |

---

## 5. Key Results & Takeaways

- Summarize key EDA insights or validation/leaderboard scores here.
