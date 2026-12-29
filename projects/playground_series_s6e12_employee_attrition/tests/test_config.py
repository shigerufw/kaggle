"""Tests for canonical project paths and MLflow configuration."""

from s6e12_attrition.config import (
    DATA_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    N_SPLITS,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_FIGURES_DIR,
)


def test_canonical_directories_exist() -> None:
    assert PROJECT_ROOT.is_dir()
    assert DATA_DIR.is_dir()
    assert MODELS_DIR.is_dir()
    assert REPORTS_FIGURES_DIR.is_dir()


def test_mlflow_and_cv_defaults() -> None:
    assert RANDOM_STATE == 42
    assert N_SPLITS == 5
    assert MLFLOW_TRACKING_URI.startswith("sqlite:///")
    assert "s6e12" in MLFLOW_EXPERIMENT_NAME
