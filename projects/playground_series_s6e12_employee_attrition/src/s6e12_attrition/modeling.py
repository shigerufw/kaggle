"""Cross-validated modeling utilities integrated with MLflow tracking."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from s6e12_attrition.config import N_SPLITS, OUTPUT_DATA_DIR, RANDOM_STATE
from s6e12_attrition.preprocessing import make_stratified_kfold
from s6e12_attrition.tracking import log_cv_results, start_experiment_run


@dataclass
class CVResult:
    """Container for Stratified K-Fold cross-validation outputs."""

    oof_predictions: np.ndarray
    test_predictions: np.ndarray | None
    fold_scores: list[float]
    oof_roc_auc: float
    fit_time_sec: float
    mlflow_run_id: str | None = None


def run_stratified_cv(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    X_test: pd.DataFrame | None = None,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    run_name: str | None = None,
    model_family: str = "sklearn",
    feature_set: str = "v0_raw",
    stage: str = "baseline",
    extra_params: dict[str, Any] | None = None,
    log_to_mlflow: bool = True,
) -> CVResult:
    """Run leak-free Stratified K-Fold CV and optionally log the run to MLflow."""
    skf = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    oof_preds = np.zeros(len(X), dtype=float)
    test_preds = np.zeros(len(X_test), dtype=float) if X_test is not None else None
    fold_scores: list[float] = []

    start = time.perf_counter()
    for train_idx, valid_idx in skf.split(X, y):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[valid_idx], y.iloc[valid_idx]

        fold_model = clone(estimator)
        fold_model.fit(X_tr, y_tr)

        va_prob = fold_model.predict_proba(X_va)[:, 1]
        oof_preds[valid_idx] = va_prob
        fold_scores.append(float(roc_auc_score(y_va, va_prob)))

        if X_test is not None and test_preds is not None:
            test_preds += fold_model.predict_proba(X_test)[:, 1] / n_splits

    elapsed = time.perf_counter() - start
    oof_auc = float(roc_auc_score(y, oof_preds))
    run_id: str | None = None

    if log_to_mlflow:
        params: dict[str, Any] = {
            "n_splits": n_splits,
            "random_state": random_state,
            "n_features": X.shape[1],
            "n_rows": X.shape[0],
        }
        if extra_params:
            params.update(extra_params)

        with start_experiment_run(
            run_name=run_name or f"{model_family}_{feature_set}",
            stage=stage,
            feature_set=feature_set,
            model_family=model_family,
        ) as run:
            log_cv_results(
                oof_roc_auc=oof_auc,
                fold_scores=fold_scores,
                fit_time_sec=elapsed,
                params=params,
            )
            run_id = run.info.run_id

    return CVResult(
        oof_predictions=oof_preds,
        test_predictions=test_preds,
        fold_scores=fold_scores,
        oof_roc_auc=oof_auc,
        fit_time_sec=elapsed,
        mlflow_run_id=run_id,
    )


FoldPredictor = Callable[[int, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def run_fold_predictor_cv(
    predict_fold: FoldPredictor,
    y: np.ndarray,
    n_test: int,
    *,
    run_name: str,
    model_family: str,
    feature_set: str,
    stage: str,
    params: dict[str, Any] | None = None,
    output_dir: Path = OUTPUT_DATA_DIR,
    log_to_mlflow: bool = True,
) -> CVResult:
    """Run canonical CV where ``predict_fold(fold, tr, va)`` returns (va, test) logits.

    The callback never receives a validation score, so it cannot early-stop on the
    validation fold. Test logits are averaged over folds, and probabilities are saved
    as ``oof_<run_name>.npy`` / ``test_<run_name>.npy``.
    """
    y = np.asarray(y)
    oof, test = np.zeros(len(y)), np.zeros(n_test)
    scores: list[float] = []
    start = time.perf_counter()
    folds = list(make_stratified_kfold().split(np.zeros(len(y)), y))
    for fold, (tr_idx, va_idx) in enumerate(folds):
        va_logit, te_logit = predict_fold(fold, tr_idx, va_idx)
        oof[va_idx] = expit(va_logit)
        test += te_logit / len(folds)
        scores.append(float(roc_auc_score(y[va_idx], va_logit)))
        print(f"[{run_name}] fold {fold + 1} AUC {scores[-1]:.6f}", flush=True)
    elapsed = time.perf_counter() - start
    test = expit(test)
    auc = float(roc_auc_score(y, oof))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"oof_{run_name}.npy", output_dir / f"test_{run_name}.npy"]
    np.save(paths[0], oof)
    np.save(paths[1], test)

    run_id: str | None = None
    if log_to_mlflow:
        with start_experiment_run(
            run_name=run_name, stage=stage, feature_set=feature_set, model_family=model_family
        ) as run:
            log_cv_results(
                oof_roc_auc=auc,
                fold_scores=scores,
                fit_time_sec=elapsed,
                params=params,
                artifacts=paths,
            )
            run_id = run.info.run_id
    print(f"[{run_name}] OOF {auc:.6f} in {elapsed:.0f}s | MLflow {run_id}", flush=True)
    return CVResult(oof, test, scores, auc, elapsed, run_id)
