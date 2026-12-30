"""Feature engineering and target/ID separation utilities for S6E12."""

from __future__ import annotations

import numpy as np
import pandas as pd

from s6e12_attrition.config import ID_COL, POSITIVE_LABEL, TARGET_COL

CATEGORICAL_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
]

BOOLEAN_COLS = ["uses_ai_tools_at_work"]


def encode_target(y: pd.Series, positive_label: str = POSITIVE_LABEL) -> pd.Series:
    """Convert binary string/bool target ('Yes'/'No') to integer 0/1."""
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        return y.astype(int)
    if pd.api.types.is_bool_dtype(y):
        return y.astype(int)
    return (y.astype(str).str.strip() == positive_label).astype(int)


def split_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    id_col: str = ID_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix ``X`` and binary integer target ``y``."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    drop_cols = [target_col]
    if id_col in df.columns:
        drop_cols.append(id_col)

    X = df.drop(columns=drop_cols).copy()
    y = encode_target(df[target_col])
    return X, y


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free domain features for S6E12 employee attrition.

    All transformations are row-wise and deterministic, so they can be applied
    identically to train and test DataFrames without fold leakage.
    """
    out = df.copy()

    if {"monthly_income", "job_level"}.issubset(out.columns):
        out["income_per_job_level"] = out["monthly_income"] / (out["job_level"] + 1e-6)
        out["log_monthly_income"] = np.log1p(out["monthly_income"].clip(lower=0))

    if {"years_at_company", "total_working_years"}.issubset(out.columns):
        out["tenure_ratio"] = out["years_at_company"] / (
            out["total_working_years"] + 0.5
        )
        prior_years = (out["total_working_years"] - out["years_at_company"]).clip(
            lower=0
        )
        out["prior_working_years"] = prior_years
        if "num_prior_companies" in out.columns:
            out["avg_years_per_prior_company"] = prior_years / (
                out["num_prior_companies"] + 1.0
            )

    if {"years_since_promotion", "years_at_company"}.issubset(out.columns):
        out["promotion_stagnation_ratio"] = out["years_since_promotion"] / (
            out["years_at_company"] + 0.5
        )

    if {"burnout_score", "engagement_score"}.issubset(out.columns):
        out["burnout_minus_engagement"] = (
            out["burnout_score"] - out["engagement_score"]
        )

    if {"burnout_score", "work_life_balance_score"}.issubset(out.columns):
        out["burnout_to_wlb_ratio"] = out["burnout_score"] / (
            out["work_life_balance_score"] + 0.5
        )

    if {"manager_support_score", "engagement_score"}.issubset(out.columns):
        out["support_x_engagement"] = (
            out["manager_support_score"] * out["engagement_score"]
        )

    if {
        "overtime_hours_per_week",
        "commute_minutes",
        "business_travel_days_per_year",
    }.issubset(out.columns):
        out["workload_index"] = (
            out["overtime_hours_per_week"]
            + out["commute_minutes"] / 60.0
            + out["business_travel_days_per_year"] / 12.0
        )

    if {"perceived_ai_job_risk", "uses_ai_tools_at_work"}.issubset(out.columns):
        out["ai_risk_x_uses_ai"] = out["perceived_ai_job_risk"] * out[
            "uses_ai_tools_at_work"
        ].astype(int)

    if {"last_review_score", "performance_rating"}.issubset(out.columns):
        out["review_per_perf_rating"] = out["last_review_score"] / (
            out["performance_rating"] + 1e-6
        )

    if {"department", "job_role"}.issubset(out.columns):
        out["dept_x_role"] = (
            out["department"].astype(str) + "__" + out["job_role"].astype(str)
        )

    return out


def cast_categoricals_for_gbdt(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Cast non-numeric columns to aligned pandas 'category' dtype for GBDTs."""
    X_tr = X_train.copy()
    X_te = X_test.copy() if X_test is not None else None

    cat_cols = X_tr.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    bool_cols = X_tr.select_dtypes(include=["bool"]).columns.tolist()

    for col in bool_cols:
        X_tr[col] = X_tr[col].astype(int)
        if X_te is not None and col in X_te.columns:
            X_te[col] = X_te[col].astype(int)

    for col in cat_cols:
        if X_te is not None and col in X_te.columns:
            categories = pd.Index(X_tr[col].astype(str).unique()).union(
                pd.Index(X_te[col].astype(str).unique())
            )
            cat_type = pd.CategoricalDtype(categories=categories)
            X_tr[col] = X_tr[col].astype(str).astype(cat_type)
            X_te[col] = X_te[col].astype(str).astype(cat_type)
        else:
            X_tr[col] = X_tr[col].astype(str).astype("category")

    return X_tr, X_te, cat_cols


def add_frequency_and_group_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add transductive frequency counts and group-relative deviations (train+test).

    Frequency and unsupervised group means use only feature values (never target),
    which is standard and leak-free in Kaggle Playground Series competitions.
    """
    n_train = len(X_train)
    combined = pd.concat([X_train, X_test], axis=0, ignore_index=True)

    # 1. Frequency encoding for discrete/high-signal columns
    freq_cols = [
        c
        for c in [
            "age",
            "job_level",
            "monthly_income",
            "stock_option_level",
            "salary_hike_pct",
            "years_at_company",
            "years_since_promotion",
            "commute_minutes",
            "overtime_hours_per_week",
            "manager_support_score",
            "burnout_score",
            "engagement_score",
            "work_life_balance_score",
            "perceived_ai_job_risk",
            "department",
            "job_role",
            "work_mode",
        ]
        if c in combined.columns
    ]
    for col in freq_cols:
        counts = combined[col].value_counts()
        combined[f"{col}_freq"] = combined[col].map(counts).astype("float32") / len(combined)

    # 2. Group-relative deviations (how an employee compares to peers in same role/work_mode)
    group_specs = [
        ("job_role", ["monthly_income", "burnout_score", "engagement_score", "overtime_hours_per_week"]),
        ("work_mode", ["burnout_score", "engagement_score", "commute_minutes", "work_life_balance_score"]),
        ("job_level", ["monthly_income", "salary_hike_pct", "years_at_company"]),
    ]
    for grp_col, val_cols in group_specs:
        if grp_col not in combined.columns:
            continue
        for val_col in val_cols:
            if val_col not in combined.columns:
                continue
            grp_mean = combined.groupby(grp_col, observed=False)[val_col].transform("mean")
            combined[f"{val_col}_diff_by_{grp_col}"] = (combined[val_col] - grp_mean).astype("float32")

    return combined.iloc[:n_train].copy(), combined.iloc[n_train:].reset_index(drop=True).copy()


def compute_oof_target_encoding(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    *,
    cols: list[str],
    pair_cols: list[tuple[str, str]] | None = None,
    smoothing: float = 20.0,
    n_inner_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute leak-free smoothed Out-of-Fold Target Encoding inside a CV fold."""
    from sklearn.model_selection import StratifiedKFold

    tr_out = X_tr.copy()
    va_out = X_va.copy()
    te_out = X_te.copy()

    global_mean = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=random_state)

    def _encode_series(
        s_tr: pd.Series,
        s_va: pd.Series,
        s_te: pd.Series,
        col_name: str,
    ) -> None:
        oof_te = np.full(len(s_tr), global_mean, dtype=np.float32)
        for in_tr_idx, in_va_idx in inner_skf.split(s_tr, y_tr):
            stats = (
                pd.DataFrame({"k": s_tr.iloc[in_tr_idx].values, "y": y_tr.iloc[in_tr_idx].values})
                .groupby("k", observed=False)["y"]
                .agg(["sum", "count"])
            )
            smooth_map = (stats["sum"] + smoothing * global_mean) / (stats["count"] + smoothing)
            oof_te[in_va_idx] = s_tr.iloc[in_va_idx].map(smooth_map).fillna(global_mean).to_numpy(dtype=np.float32)

        full_stats = (
            pd.DataFrame({"k": s_tr.values, "y": y_tr.values})
            .groupby("k", observed=False)["y"]
            .agg(["sum", "count"])
        )
        full_map = (full_stats["sum"] + smoothing * global_mean) / (full_stats["count"] + smoothing)

        tr_out[col_name] = oof_te
        va_out[col_name] = s_va.map(full_map).fillna(global_mean).to_numpy(dtype=np.float32)
        te_out[col_name] = s_te.map(full_map).fillna(global_mean).to_numpy(dtype=np.float32)

    for col in cols:
        if col in X_tr.columns:
            _encode_series(
                X_tr[col].astype(str),
                X_va[col].astype(str),
                X_te[col].astype(str),
                f"te_{col}",
            )

    for c1, c2 in pair_cols or []:
        if c1 in X_tr.columns and c2 in X_tr.columns:
            k_tr = X_tr[c1].astype(str) + "_" + X_tr[c2].astype(str)
            k_va = X_va[c1].astype(str) + "_" + X_va[c2].astype(str)
            k_te = X_te[c1].astype(str) + "_" + X_te[c2].astype(str)
            _encode_series(k_tr, k_va, k_te, f"te_{c1}_x_{c2}")

    return tr_out, va_out, te_out
