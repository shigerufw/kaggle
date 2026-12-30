"""Ensembling utilities: AUC Hill-Climbing, Logit Meta-Stacking, and GBDT Meta-Learner."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from s6e12_attrition.config import N_SPLITS, RANDOM_STATE
from s6e12_attrition.preprocessing import make_stratified_kfold


@dataclass
class HillClimbResult:
    """Outputs from greedy forward AUC hill-climbing."""

    weights: dict[str, float]
    oof_probs: np.ndarray
    test_probs: np.ndarray
    oof_roc_auc: float
    history: list[tuple[str, float, float]]


@dataclass
class MetaStackResult:
    """Outputs from out-of-fold Level-2 meta-stacking."""

    oof_probs: np.ndarray
    test_probs: np.ndarray
    oof_roc_auc: float
    fold_scores: list[float]
    feature_weights: dict[str, float] | None = None


def hill_climb_oof_weights(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    *,
    use_logits: bool = True,
    max_steps: int = 25,
    weight_grid: tuple[float, ...] = (
        0.02,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
    ),
    min_gain: float = 1e-6,
) -> HillClimbResult:
    """Greedy forward hill-climbing directly optimizing OOF ROC AUC."""
    names = list(oof_dict.keys())
    if not names:
        raise ValueError("oof_dict must contain at least one model.")

    eps = 1e-6
    oof_space = {
        k: logit(np.clip(v, eps, 1.0 - eps)) if use_logits else np.asarray(v, dtype=float)
        for k, v in oof_dict.items()
    }
    test_space = {
        k: logit(np.clip(test_dict[k], eps, 1.0 - eps))
        if use_logits
        else np.asarray(test_dict[k], dtype=float)
        for k in names
    }

    # Start from the single strongest model by OOF ROC AUC
    scores = {k: float(roc_auc_score(y, oof_space[k])) for k in names}
    best_first = max(scores, key=lambda k: scores[k])
    cur_oof = oof_space[best_first].copy()
    cur_test = test_space[best_first].copy()
    cur_auc = scores[best_first]

    weights = {k: 0.0 for k in names}
    weights[best_first] = 1.0
    history: list[tuple[str, float, float]] = [(best_first, 1.0, cur_auc)]

    for _ in range(max_steps):
        best_step: tuple[str, float, float] | None = None
        for cand in names:
            cand_oof = oof_space[cand]
            for w in weight_grid:
                blended = (1.0 - w) * cur_oof + w * cand_oof
                auc = float(roc_auc_score(y, blended))
                if auc > cur_auc + min_gain and (best_step is None or auc > best_step[2]):
                    best_step = (cand, w, auc)

        if best_step is None:
            break

        cand, w, new_auc = best_step
        cur_oof = (1.0 - w) * cur_oof + w * oof_space[cand]
        cur_test = (1.0 - w) * cur_test + w * test_space[cand]
        for k in weights:
            weights[k] *= 1.0 - w
        weights[cand] += w
        cur_auc = new_auc
        history.append((cand, w, cur_auc))

    final_oof = expit(cur_oof) if use_logits else np.clip(cur_oof, 0.0, 1.0)
    final_test = expit(cur_test) if use_logits else np.clip(cur_test, 0.0, 1.0)

    return HillClimbResult(
        weights=weights,
        oof_probs=final_oof,
        test_probs=final_test,
        oof_roc_auc=float(roc_auc_score(y, final_oof)),
        history=history,
    )


def run_logit_meta_stacker(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    *,
    c_reg: float = 0.5,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> MetaStackResult:
    """5-fold out-of-fold LogisticRegression meta-stacker on model log-odds."""
    names = list(oof_dict.keys())
    eps = 1e-6
    X_oof = np.column_stack([logit(np.clip(oof_dict[k], eps, 1.0 - eps)) for k in names])
    X_te = np.column_stack([logit(np.clip(test_dict[k], eps, 1.0 - eps)) for k in names])

    skf = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    stack_oof = np.zeros(len(y), dtype=np.float64)
    stack_test = np.zeros(len(X_te), dtype=np.float64)
    fold_scores: list[float] = []
    coefs = []

    for tr_idx, va_idx in skf.split(X_oof, y):
        meta = LogisticRegression(C=c_reg, max_iter=500, random_state=random_state)
        meta.fit(X_oof[tr_idx], y[tr_idx])
        va_p = meta.predict_proba(X_oof[va_idx])[:, 1]
        stack_oof[va_idx] = va_p
        fold_scores.append(float(roc_auc_score(y[va_idx], va_p)))
        stack_test += meta.predict_proba(X_te)[:, 1] / n_splits
        coefs.append(meta.coef_[0])

    mean_coefs = np.mean(coefs, axis=0)
    return MetaStackResult(
        oof_probs=stack_oof,
        test_probs=stack_test,
        oof_roc_auc=float(roc_auc_score(y, stack_oof)),
        fold_scores=fold_scores,
        feature_weights={k: float(c) for k, c in zip(names, mean_coefs)},
    )


def run_gbdt_meta_stacker(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    y: np.ndarray,
    *,
    context_train: pd.DataFrame | None = None,
    context_test: pd.DataFrame | None = None,
    n_splits: int = N_SPLITS,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> MetaStackResult:
    """Shallow 5-fold LightGBM Level-2 meta-learner over logits + dispersion + context."""
    names = list(oof_dict.keys())
    eps = 1e-6

    oof_mat = np.column_stack([logit(np.clip(oof_dict[k], eps, 1.0 - eps)) for k in names])
    te_mat = np.column_stack([logit(np.clip(test_dict[k], eps, 1.0 - eps)) for k in names])

    X_tr_meta = pd.DataFrame(oof_mat, columns=[f"logit_{k}" for k in names])
    X_te_meta = pd.DataFrame(te_mat, columns=[f"logit_{k}" for k in names])

    X_tr_meta["logit_mean"] = oof_mat.mean(axis=1)
    X_tr_meta["logit_std"] = oof_mat.std(axis=1)
    X_tr_meta["logit_max_minus_min"] = oof_mat.max(axis=1) - oof_mat.min(axis=1)

    X_te_meta["logit_mean"] = te_mat.mean(axis=1)
    X_te_meta["logit_std"] = te_mat.std(axis=1)
    X_te_meta["logit_max_minus_min"] = te_mat.max(axis=1) - te_mat.min(axis=1)

    if context_train is not None and context_test is not None:
        X_tr_meta = pd.concat([X_tr_meta, context_train.reset_index(drop=True)], axis=1)
        X_te_meta = pd.concat([X_te_meta, context_test.reset_index(drop=True)], axis=1)

    skf = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    stack_oof = np.zeros(len(y), dtype=np.float64)
    stack_test = np.zeros(len(X_te_meta), dtype=np.float64)
    fold_scores: list[float] = []

    for tr_idx, va_idx in skf.split(X_tr_meta, y):
        meta = lgb.LGBMClassifier(
            objective="binary",
            metric="auc",
            n_estimators=800,
            learning_rate=0.02,
            max_depth=3,
            num_leaves=7,
            min_child_samples=200,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=5.0,
            reg_lambda=20.0,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )
        meta.fit(
            X_tr_meta.iloc[tr_idx],
            y[tr_idx],
            eval_set=[(X_tr_meta.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        va_p = meta.predict_proba(X_tr_meta.iloc[va_idx])[:, 1]
        stack_oof[va_idx] = va_p
        fold_scores.append(float(roc_auc_score(y[va_idx], va_p)))
        stack_test += meta.predict_proba(X_te_meta)[:, 1] / n_splits

    return MetaStackResult(
        oof_probs=stack_oof,
        test_probs=stack_test,
        oof_roc_auc=float(roc_auc_score(y, stack_oof)),
        fold_scores=fold_scores,
    )


def _fit_ridge_logit(Z: np.ndarray, y: np.ndarray, l2: float, n_iter: int = 8) -> np.ndarray:
    """Newton solver for L2 logistic regression; last column is the free intercept."""
    w = np.zeros(Z.shape[1])
    w[-1] = logit(y.mean())
    pen = np.eye(Z.shape[1]) * l2
    pen[-1, -1] = 0.0
    for _ in range(n_iter):
        p = expit(Z @ w)
        hess = (Z * (p * (1 - p))[:, None]).T @ Z + pen
        w -= np.linalg.solve(hess, Z.T @ (p - y) + pen @ w)
    return w


def run_ridge_logit_stacker(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray] | None,
    y: np.ndarray,
    *,
    l2: float = 300.0,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> MetaStackResult:
    """Cross-fitted ridge logistic stack on standardized model logits."""
    names = list(oof_dict)
    eps = 1e-6
    M = np.column_stack([logit(np.clip(oof_dict[k], eps, 1 - eps)) for k in names])
    mu, sd = M.mean(0), M.std(0)
    Z = np.c_[(M - mu) / sd, np.ones(len(M))]
    Zt = None
    if test_dict is not None:
        T = np.column_stack([logit(np.clip(test_dict[k], eps, 1 - eps)) for k in names])
        Zt = np.c_[(T - mu) / sd, np.ones(len(T))]

    oof = np.zeros(len(y))
    test_logit = np.zeros(0 if Zt is None else len(Zt))
    scores, coefs = [], []
    for tr, va in make_stratified_kfold(n_splits, random_state).split(Z, y):
        w = _fit_ridge_logit(Z[tr], y[tr], l2)
        oof[va] = expit(Z[va] @ w)
        scores.append(float(roc_auc_score(y[va], oof[va])))
        coefs.append(w[:-1])
        if Zt is not None:
            test_logit += Zt @ w / n_splits
    return MetaStackResult(
        oof_probs=oof,
        test_probs=expit(test_logit),
        oof_roc_auc=float(roc_auc_score(y, oof)),
        fold_scores=scores,
        feature_weights=dict(zip(names, np.mean(coefs, axis=0).tolist())),
    )


def stack_gate(
    base: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    y: np.ndarray,
    *,
    min_gain: float = 2e-5,
    min_folds: int = 4,
    seeds: tuple[int, ...] = (42, 7),
    l2: float = 300.0,
) -> tuple[bool, pd.DataFrame]:
    """v5 promotion gate: stack gain under every meta seed and in most canonical folds."""
    rows = []
    folds = [va for _, va in make_stratified_kfold().split(np.zeros(len(y)), y)]
    for seed in seeds:
        a = run_ridge_logit_stacker(base, None, y, l2=l2, random_state=seed)
        b = run_ridge_logit_stacker({**base, **candidate}, None, y, l2=l2, random_state=seed)
        up = sum(
            roc_auc_score(y[f], b.oof_probs[f]) > roc_auc_score(y[f], a.oof_probs[f])
            for f in folds
        )
        rows.append(
            {
                "meta_seed": seed,
                "before": a.oof_roc_auc,
                "after": b.oof_roc_auc,
                "gain": b.oof_roc_auc - a.oof_roc_auc,
                "folds_up": up,
            }
        )
    table = pd.DataFrame(rows)
    passed = bool((table["gain"] >= min_gain).all() and (table["folds_up"] >= min_folds).all())
    return passed, table
