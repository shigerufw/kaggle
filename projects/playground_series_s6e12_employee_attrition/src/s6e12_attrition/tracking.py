"""MLflow experiment tracking helpers for disciplined model experimentation."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from s6e12_attrition.config import (
    MLFLOW_ARTIFACTS_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    PROJECT_ROOT,
)


def _import_mlflow() -> Any:
    """Import mlflow lazily with a clear installation hint if missing."""
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError(
            "mlflow is required for experiment tracking. "
            "Install it with: pip install -r requirements.txt"
        ) from exc
    return mlflow


def get_git_commit_sha(repo_dir: Path = PROJECT_ROOT) -> str:
    """Return the short Git commit SHA for run provenance, or 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def configure_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifact_location: Path | None = MLFLOW_ARTIFACTS_DIR,
) -> str:
    """Configure MLflow tracking URI and ensure the experiment exists."""
    mlflow = _import_mlflow()
    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifact_uri = artifact_location.as_uri() if artifact_location else None
        if artifact_location is not None:
            artifact_location.mkdir(parents=True, exist_ok=True)
        experiment_id = mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifact_uri,
        )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_name)
    return str(experiment_id)


@contextmanager
def start_experiment_run(
    run_name: str,
    *,
    stage: str = "baseline",
    feature_set: str = "v0_raw",
    model_family: str = "unknown",
    tags: dict[str, str] | None = None,
    nested: bool = False,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> Iterator[Any]:
    """Context manager that configures MLflow and logs standard project metadata."""
    mlflow = _import_mlflow()
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    run_tags = {
        "stage": stage,
        "feature_set": feature_set,
        "model_family": model_family,
        "git_commit": get_git_commit_sha(),
    }
    if tags:
        run_tags.update(tags)

    with mlflow.start_run(run_name=run_name, nested=nested, tags=run_tags) as run:
        mlflow.log_params(
            {
                "stage": stage,
                "feature_set": feature_set,
                "model_family": model_family,
            }
        )
        yield run


def log_cv_results(
    *,
    oof_roc_auc: float,
    fold_scores: list[float],
    fit_time_sec: float,
    params: dict[str, Any] | None = None,
    artifacts: list[Path] | None = None,
) -> None:
    """Log standardized Stratified K-Fold CV metrics, params, and artifacts."""
    mlflow = _import_mlflow()

    if params:
        mlflow.log_params({k: str(v) for k, v in params.items()})

    mean_score = sum(fold_scores) / len(fold_scores)
    variance = sum((s - mean_score) ** 2 for s in fold_scores) / len(fold_scores)
    std_score = variance**0.5

    metrics: dict[str, float] = {
        "oof_roc_auc": float(oof_roc_auc),
        "cv_roc_auc_mean": float(mean_score),
        "cv_roc_auc_std": float(std_score),
        "fit_time_sec": float(fit_time_sec),
    }
    for idx, score in enumerate(fold_scores, start=1):
        metrics[f"fold_{idx}_roc_auc"] = float(score)

    mlflow.log_metrics(metrics)

    if artifacts:
        for artifact_path in artifacts:
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path))


def load_experiment_runs(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> Any:
    """Return a DataFrame of all MLflow runs ordered by OOF ROC AUC descending."""
    mlflow = _import_mlflow()
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=["metrics.oof_roc_auc DESC"],
    )
    return runs
