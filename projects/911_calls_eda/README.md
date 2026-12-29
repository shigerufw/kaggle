# 911 Calls Data Project — Exploratory Data Analysis

> **Kaggle Source:** [Emergency - 911 Calls (Montgomery County, PA)](https://www.kaggle.com/datasets/mchirico/montcoalert)  
> **Task Type:** Exploratory Data Analysis (EDA) & Visualization

---

## 1. Problem Definition

Analyze emergency 911 call records from Montgomery County, PA to uncover call volume trends by emergency reason (EMS, Fire, Traffic), township, zip code, day of week, month, and hour of day.

---

## 2. Dataset Setup

Download `911.csv` from [Kaggle (`mchirico/montcoalert`)](https://www.kaggle.com/datasets/mchirico/montcoalert) and place it in `data/raw/`:

```bash
kaggle datasets download -d mchirico/montcoalert -p data/raw/ --unzip
```

Expected fields: `lat`, `lng`, `desc`, `zip`, `title`, `timeStamp`, `twp`, `addr`, `e`.

---

## 3. Project Structure

```text
911_calls_eda/
├── data/
│   ├── raw/            # Place 911.csv here (git-ignored)
│   ├── processed/      # Cleaned / derived tables (git-ignored)
│   ├── sample/         # Optional small tracked sample data
│   └── output/         # Exported plots / reports (git-ignored)
├── docs/               # Project notes and data dictionary
├── notebooks/
│   └── 01_911_calls_exploration.ipynb
├── src/                # Reusable helper modules
└── README.md
```

---

## 4. Notebooks

| Notebook | Description |
|---|---|
| [`notebooks/01_911_calls_exploration.ipynb`](notebooks/01_911_calls_exploration.ipynb) | End-to-end exploratory analysis of 911 call categories, temporal patterns, heatmaps, and clustermaps |
