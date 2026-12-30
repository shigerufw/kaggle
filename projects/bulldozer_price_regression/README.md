# Blue Book for Bulldozers — Sale Price Regression ML

> **Kaggle Source:** [Blue Book for Bulldozers](https://www.kaggle.com/c/bluebook-for-bulldozers)  
> **Task Type:** Tabular Time-Series Regression (Machine Learning)  
> **Evaluation Metric:** RMSLE (Root Mean Squared Log Error)

---

## 1. Problem Definition

Predict the future auction sale price of heavy equipment (bulldozers) given equipment specifications, usage history, and historical auction records.

---

## 2. Dataset Setup

Download the competition dataset from [Kaggle (`bluebook-for-bulldozers`)](https://www.kaggle.com/c/bluebook-for-bulldozers) and extract into `data/raw/`:

```bash
kaggle competitions download -c bluebook-for-bulldozers -p data/raw/
unzip data/raw/bluebook-for-bulldozers.zip -d data/raw/
```

Key files: `TrainAndValid.csv`, `Test.csv`, `Data Dictionary.xlsx`.

---

## 3. Project Structure

```text
bulldozer_price_regression/
├── data/
│   ├── raw/            # Place TrainAndValid.csv / Test.csv here (git-ignored)
│   ├── processed/      # Cleaned / feature-engineered datasets (git-ignored)
│   ├── sample/         # Optional small tracked sample data
│   └── output/         # Predictions, submissions, saved models (git-ignored)
├── docs/               # Competition notes and experiment tracking
├── notebooks/
│   └── 01_bulldozer_price_regression.ipynb
├── src/                # Reusable preprocessing, feature engineering & evaluation helpers
└── README.md
```

---

## 4. Notebooks

| Notebook | Description |
|---|---|
| [`notebooks/01_bulldozer_price_regression.ipynb`](notebooks/01_bulldozer_price_regression.ipynb) | End-to-end tabular ML workflow: EDA, datetime feature engineering, missing-value & categorical encoding, Random Forest modeling, hyperparameter tuning, and feature importance |
