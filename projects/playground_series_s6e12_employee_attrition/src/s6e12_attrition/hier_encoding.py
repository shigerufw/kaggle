"""v5 digit features + nested hierarchical target encoding for every raw column.

Each exact value's attrition rate is shrunk toward the rate of its quantile bin,
which is itself shrunk toward the fold prior. Training rows are encoded with inner
folds; validation and test rows use the full outer training part.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

from s6e12_attrition.features import cast_categoricals_for_gbdt

FLOOR_PAIRS = [
    ("burnout_score", "engagement_score"),
    ("burnout_score", "manager_support_score"),
    ("engagement_score", "manager_support_score"),
    ("overtime_hours_per_week", "burnout_score"),
]
EXACT_PAIRS = [
    ("work_mode", "job_role"),
    ("work_mode", "department"),
    ("job_role", "job_level"),
]


@dataclass
class HierCodes:
    """Integer key/bin codes over train rows followed by test rows."""

    keys: dict[str, np.ndarray]
    bins: dict[str, np.ndarray]
    n_train: int


def add_digit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Integer part and tenths digit of each float column, plus generator cap flags."""
    out: dict[str, np.ndarray] = {}
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            out[f"{col}_fl"] = np.floor(df[col]).to_numpy()
            out[f"{col}_dec"] = (np.round(df[col] * 10) % 10).to_numpy()
    if {"total_working_years", "age"}.issubset(df.columns):
        out["cap_total_years"] = (
            (df["total_working_years"] == df["age"] - 20).astype(int).to_numpy()
        )
    if {"years_since_promotion", "years_at_company"}.issubset(df.columns):
        out["cap_promo"] = (
            (df["years_since_promotion"] == df["years_at_company"]).astype(int).to_numpy()
        )
    return pd.DataFrame(out, index=df.index)


def build_hier_inputs(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    n_bins: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame, HierCodes]:
    """Return GBDT-ready base frames and label-free codes shared by train and test."""
    n_train = len(X_train)
    X = pd.concat([X_train, X_test], ignore_index=True)
    gbdt, _, _ = cast_categoricals_for_gbdt(X)
    base = pd.concat([gbdt, add_digit_features(X)], axis=1)

    keys = {c: pd.factorize(X[c])[0] for c in X.columns}
    for a, b in FLOOR_PAIRS:
        if {a, b}.issubset(X.columns):
            pair = pd.DataFrame({"a": np.floor(X[a]), "b": np.floor(X[b])})
            keys[f"{a}_x_{b}"] = pair.groupby(["a", "b"]).ngroup().to_numpy()
    for a, b in EXACT_PAIRS:
        if {a, b}.issubset(X.columns):
            keys[f"{a}_x_{b}"] = X.groupby([a, b]).ngroup().to_numpy()

    bins: dict[str, np.ndarray] = {}
    for name in keys:
        numeric = (
            name in X.columns
            and pd.api.types.is_numeric_dtype(X[name])
            and not pd.api.types.is_bool_dtype(X[name])
            and X[name].nunique() > n_bins
        )
        bins[name] = (
            pd.qcut(X[name], n_bins, labels=False, duplicates="drop").to_numpy()
            if numeric
            else np.zeros(len(X), dtype=int)
        )
    codes = HierCodes(keys=keys, bins=bins, n_train=n_train)
    return (
        base.iloc[:n_train].copy(),
        base.iloc[n_train:].reset_index(drop=True).copy(),
        codes,
    )


def _encode(
    key: np.ndarray,
    bin_: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    out_idx: np.ndarray,
    prior: float,
    m_value: float,
    m_bin: float,
) -> np.ndarray:
    n_key, n_bin = int(key.max()) + 1, int(bin_.max()) + 1
    bin_rate = (np.bincount(bin_[fit_idx], y[fit_idx], n_bin) + m_bin * prior) / (
        np.bincount(bin_[fit_idx], minlength=n_bin) + m_bin
    )
    pos = np.bincount(key[fit_idx], y[fit_idx], n_key)[key[out_idx]]
    cnt = np.bincount(key[fit_idx], minlength=n_key)[key[out_idx]]
    return logit((pos + m_value * bin_rate[bin_[out_idx]]) / (cnt + m_value))


def hierarchical_te_fold(
    codes: HierCodes,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    m_value: float = 40.0,
    m_bin: float = 50.0,
    n_inner_splits: int = 5,
    random_state: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Encode one outer fold; returns (train, validation, test) logit-rate frames."""
    y = np.asarray(y, dtype=float)
    prior = float(y[tr_idx].mean())
    n_all = len(next(iter(codes.keys.values())))
    te_idx = np.arange(codes.n_train, n_all)
    inner = list(
        StratifiedKFold(n_inner_splits, shuffle=True, random_state=random_state).split(
            tr_idx, y[tr_idx]
        )
    )
    cols = list(codes.keys)
    tr = np.zeros((len(tr_idx), len(cols)), np.float32)
    va = np.zeros((len(va_idx), len(cols)), np.float32)
    te = np.zeros((len(te_idx), len(cols)), np.float32)
    for q, name in enumerate(cols):
        key, bin_ = codes.keys[name], codes.bins[name]
        va[:, q] = _encode(key, bin_, y, tr_idx, va_idx, prior, m_value, m_bin)
        te[:, q] = _encode(key, bin_, y, tr_idx, te_idx, prior, m_value, m_bin)
        for i, j in inner:
            tr[j, q] = _encode(
                key, bin_, y, tr_idx[i], tr_idx[j], prior, m_value, m_bin
            )
    names = [f"te_{c}" for c in cols]
    return (
        pd.DataFrame(tr, columns=names),
        pd.DataFrame(va, columns=names),
        pd.DataFrame(te, columns=names),
    )
