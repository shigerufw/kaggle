"""Sparse One-Hot 'Staircase' GLM for discrete step-function signal & init_score."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from s6e12_attrition.config import N_SPLITS, RANDOM_STATE
from s6e12_attrition.features import build_staircase_token_frame
from s6e12_attrition.preprocessing import make_stratified_kfold


@dataclass
class StaircaseGLMResult:
    """Outputs from 5-fold Sparse One-Hot Staircase GLM."""

    oof_probs: np.ndarray
    test_probs: np.ndarray
    oof_logits: np.ndarray
    test_logits: np.ndarray
    fold_scores: list[float]
    oof_roc_auc: float
    fit_time_sec: float
    n_ohe_features: int


def run_staircase_ohe_glm_cv(
    X_train_raw: pd.DataFrame,
    y: pd.Series,
    X_test_raw: pd.DataFrame,
    *,
    c_reg: float = 0.05,
    min_frequency: int = 10,
    max_iter: int = 400,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    pair_cols: list[tuple[str, str]] | None = None,
) -> StaircaseGLMResult:
    """Fit a leak-free 5-fold Sparse One-Hot Staircase LogisticRegression."""
    X_tr_tok = build_staircase_token_frame(X_train_raw, pair_cols=pair_cols)
    X_te_tok = build_staircase_token_frame(X_test_raw, pair_cols=pair_cols)

    skf = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    oof_probs = np.zeros(len(X_tr_tok), dtype=np.float64)
    test_probs = np.zeros(len(X_te_tok), dtype=np.float64)
    fold_scores: list[float] = []
    n_ohe = 0

    t0 = time.perf_counter()
    for tr_idx, va_idx in skf.split(X_tr_tok, y):
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency)
        X_tr_sp = ohe.fit_transform(X_tr_tok.iloc[tr_idx])
        X_va_sp = ohe.transform(X_tr_tok.iloc[va_idx])
        X_te_sp = ohe.transform(X_te_tok)
        n_ohe = int(X_tr_sp.shape[1])

        clf = LogisticRegression(
            C=c_reg,
            solver="lbfgs",
            max_iter=max_iter,
            random_state=random_state,
        )
        clf.fit(X_tr_sp, y.iloc[tr_idx])

        va_p = clf.predict_proba(X_va_sp)[:, 1]
        oof_probs[va_idx] = va_p
        fold_scores.append(float(roc_auc_score(y.iloc[va_idx], va_p)))
        test_probs += clf.predict_proba(X_te_sp)[:, 1] / n_splits

    elapsed = time.perf_counter() - t0
    eps = 1e-6
    oof_logits = logit(np.clip(oof_probs, eps, 1.0 - eps))
    test_logits = logit(np.clip(test_probs, eps, 1.0 - eps))

    return StaircaseGLMResult(
        oof_probs=oof_probs,
        test_probs=test_probs,
        oof_logits=oof_logits,
        test_logits=test_logits,
        fold_scores=fold_scores,
        oof_roc_auc=float(roc_auc_score(y, oof_probs)),
        fit_time_sec=elapsed,
        n_ohe_features=n_ohe,
    )


def nested_staircase_logits_fold(
    X_train_raw: pd.DataFrame,
    y: pd.Series,
    X_test_raw: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    c_reg: float = 0.05,
    min_frequency: int = 10,
    max_iter: int = 400,
    n_inner_splits: int = 5,
    random_state: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GLM logits for one outer fold that never expose validation labels.

    Reusing plain 5-fold OOF logits as a feature lets training rows be scored by
    GLMs fitted on the validation fold. Here training rows are scored by inner-fold
    GLMs, and validation/test rows by a GLM fitted on the outer training part only.
    """
    from sklearn.model_selection import StratifiedKFold

    y_arr = np.asarray(y)
    tok = build_staircase_token_frame(X_train_raw)
    tok_te = build_staircase_token_frame(X_test_raw)

    def _fit(idx: np.ndarray) -> tuple[OneHotEncoder, LogisticRegression]:
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency)
        clf = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=max_iter)
        clf.fit(ohe.fit_transform(tok.iloc[idx]), y_arr[idx])
        return ohe, clf

    tr_logit = np.zeros(len(tr_idx))
    inner = StratifiedKFold(n_inner_splits, shuffle=True, random_state=random_state)
    for i, j in inner.split(tr_idx, y_arr[tr_idx]):
        ohe, clf = _fit(tr_idx[i])
        tr_logit[j] = clf.decision_function(ohe.transform(tok.iloc[tr_idx[j]]))
    ohe, clf = _fit(tr_idx)
    return (
        tr_logit,
        clf.decision_function(ohe.transform(tok.iloc[va_idx])),
        clf.decision_function(ohe.transform(tok_te)),
    )
