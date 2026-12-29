"""Tests for MLflow experiment tracking helpers using an isolated tmp SQLite store."""

from pathlib import Path

import mlflow

from s6e12_attrition.tracking import (
    configure_mlflow,
    log_cv_results,
    start_experiment_run,
)


def test_mlflow_cv_run_logging(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    exp_name = "test-s6e12-experiment"
    artifact_dir = tmp_path / "artifacts"

    exp_id = configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=exp_name,
        artifact_location=artifact_dir,
    )
    assert exp_id

    sample_artifact = tmp_path / "summary.txt"
    sample_artifact.write_text("oof_roc_auc=0.85\n", encoding="utf-8")

    with start_experiment_run(
        run_name="unit_test_logreg",
        stage="baseline",
        feature_set="v0_raw",
        model_family="logistic_regression",
        tracking_uri=tracking_uri,
        experiment_name=exp_name,
    ) as run:
        log_cv_results(
            oof_roc_auc=0.85,
            fold_scores=[0.84, 0.85, 0.86],
            fit_time_sec=1.23,
            params={"C": 1.0, "n_splits": 3},
            artifacts=[sample_artifact],
        )
        run_id = run.info.run_id

    logged = mlflow.get_run(run_id)
    assert logged.data.metrics["oof_roc_auc"] == 0.85
    assert logged.data.metrics["cv_roc_auc_mean"] == 0.85
    assert logged.data.metrics["fold_1_roc_auc"] == 0.84
    assert logged.data.params["model_family"] == "logistic_regression"
    assert logged.data.tags["stage"] == "baseline"
