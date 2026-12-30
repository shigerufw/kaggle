"""Canonical paths, CV settings, and MLflow configuration."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
OUTPUT_DATA_DIR = DATA_DIR / "output"

# Artifacts & reports
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_FIGURES_DIR = REPORTS_DIR / "figures"

# Canonical dataset columns & CV settings
ID_COL = "id"
TARGET_COL = "attrition"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"
RANDOM_STATE = 42
N_SPLITS = 5

# MLflow local tracking configuration (SQLite backend + local artifacts)
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"
MLFLOW_EXPERIMENT_NAME = "playground-series-s6e12-employee-attrition"
