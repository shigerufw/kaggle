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

# Causal-style order: context columns first, then drivers, then resulting scores.
GENERATOR_COLUMN_ORDER = [
    "gender", "marital_status", "age", "education_level", "department", "job_role",
    "job_level", "total_working_years", "years_at_company", "num_prior_companies",
    "years_since_promotion", "monthly_income", "stock_option_level", "work_mode",
    "commute_minutes", "business_travel_days_per_year", "training_hours",
    "uses_ai_tools_at_work", "perceived_ai_job_risk", "overtime_hours_per_week",
    "manager_support_score", "burnout_score", "work_life_balance_score",
    "engagement_score", "performance_rating", "salary_hike_pct", "last_review_score",
]  # fmt: skip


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


def add_v3_generator_and_consistency_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract synthetic generator discretization & career-timeline fingerprints.

    All operations are strictly row-wise and deterministic (zero target leakage).
    """
    out = df.copy()
    float_cols = [
        "salary_hike_pct",
        "years_at_company",
        "total_working_years",
        "years_since_promotion",
        "overtime_hours_per_week",
        "manager_support_score",
        "burnout_score",
        "engagement_score",
        "work_life_balance_score",
        "last_review_score",
        "perceived_ai_job_risk",
    ]
    present_floats = [c for c in float_cols if c in out.columns]
    int_flags: list[np.ndarray] = []
    for col in present_floats:
        frac = np.round(out[col].to_numpy(dtype=np.float64) % 1.0, 2)
        is_int = (frac == 0.0).astype(np.int8)
        out[f"{col}_is_int"] = is_int
        out[f"{col}_tenths"] = np.round(frac * 10).astype(np.int8)
        int_flags.append(is_int)
    if int_flags:
        out["n_int_floats"] = np.sum(int_flags, axis=0).astype(np.int8)

    score_cols = [
        c
        for c in [
            "manager_support_score",
            "burnout_score",
            "engagement_score",
            "work_life_balance_score",
            "last_review_score",
            "perceived_ai_job_risk",
        ]
        if c in out.columns
    ]
    if score_cols:
        out["n_scores_at_10"] = np.sum(
            [out[c].to_numpy() == 10.0 for c in score_cols], axis=0
        ).astype(np.int8)
        out["n_scores_at_1"] = np.sum(
            [out[c].to_numpy() == 1.0 for c in score_cols], axis=0
        ).astype(np.int8)

    if {"age", "total_working_years"}.issubset(out.columns):
        diff = (out["age"] - out["total_working_years"]).astype(np.float32)
        out["implied_career_start_age"] = diff
        out["impossible_start_age_flag"] = (diff < 18.0).astype(np.int8)

    if {"total_working_years", "years_at_company"}.issubset(out.columns):
        diff = (out["total_working_years"] - out["years_at_company"]).astype(np.float32)
        out["prior_exp_raw_diff"] = diff
        out["negative_prior_exp_flag"] = (diff < 0.0).astype(np.int8)

    if {"years_at_company", "years_since_promotion"}.issubset(out.columns):
        diff = (out["years_at_company"] - out["years_since_promotion"]).astype(np.float32)
        out["tenure_minus_promo_raw"] = diff
        out["promo_exceeds_tenure_flag"] = (diff < 0.0).astype(np.int8)

    return out


def build_staircase_token_frame(
    df: pd.DataFrame,
    *,
    pair_cols: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Build exact string tokens + floor staircase tokens + 2-way crosses for OHE-GLM."""
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        out[col] = df[col].astype(str)

    floor_cols = [
        c
        for c in [
            "burnout_score",
            "engagement_score",
            "manager_support_score",
            "work_life_balance_score",
            "overtime_hours_per_week",
            "years_at_company",
            "salary_hike_pct",
            "perceived_ai_job_risk",
        ]
        if c in df.columns
    ]
    for col in floor_cols:
        out[f"{col}_floor"] = np.floor(df[col].astype(float)).astype(int).astype(str)

    default_pairs = [
        ("work_mode", "department"),
        ("work_mode", "job_role"),
        ("job_level", "stock_option_level"),
        ("performance_rating", "job_level"),
        ("burnout_score_floor", "engagement_score_floor"),
        ("burnout_score_floor", "work_mode"),
        ("engagement_score_floor", "work_mode"),
        ("manager_support_score_floor", "burnout_score_floor"),
        ("overtime_hours_per_week_floor", "work_mode"),
    ]
    for a, b in pair_cols if pair_cols is not None else default_pairs:
        if a in out.columns and b in out.columns:
            out[f"{a}__{b}"] = out[a] + "|" + out[b]

    return out


def compute_dual_smoothing_te(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    *,
    col: str = "monthly_income",
    smoothings: tuple[float, ...] = (20.0, 100.0),
    n_inner_splits: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute leak-free inner-K-fold TE at multiple smoothing bandwidths."""
    from sklearn.model_selection import StratifiedKFold

    tr_out = X_tr.copy()
    va_out = X_va.copy()
    te_out = X_te.copy()

    if col not in X_tr.columns:
        return tr_out, va_out, te_out

    global_mean = float(y_tr.mean())
    inner_skf = StratifiedKFold(
        n_splits=n_inner_splits, shuffle=True, random_state=random_state
    )
    s_tr = X_tr[col].astype(str)
    s_va = X_va[col].astype(str)
    s_te = X_te[col].astype(str)

    full_stats = (
        pd.DataFrame({"k": s_tr.values, "y": y_tr.values})
        .groupby("k", observed=False)["y"]
        .agg(["sum", "count"])
    )

    for m in smoothings:
        oof_te = np.full(len(s_tr), global_mean, dtype=np.float32)
        for in_tr_idx, in_va_idx in inner_skf.split(s_tr, y_tr):
            st = (
                pd.DataFrame(
                    {"k": s_tr.iloc[in_tr_idx].values, "y": y_tr.iloc[in_tr_idx].values}
                )
                .groupby("k", observed=False)["y"]
                .agg(["sum", "count"])
            )
            sm = (st["sum"] + m * global_mean) / (st["count"] + m)
            oof_te[in_va_idx] = (
                s_tr.iloc[in_va_idx].map(sm).fillna(global_mean).to_numpy(dtype=np.float32)
            )
        full_sm = (full_stats["sum"] + m * global_mean) / (full_stats["count"] + m)
        col_name = f"te_{col}_m{int(m)}"
        tr_out[col_name] = oof_te
        va_out[col_name] = s_va.map(full_sm).fillna(global_mean).to_numpy(dtype=np.float32)
        te_out[col_name] = s_te.map(full_sm).fillna(global_mean).to_numpy(dtype=np.float32)

    return tr_out, va_out, te_out


def compute_structural_residuals(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    target_specs: dict[str, list[str]] | None = None,
    n_splits: int = 5,
    n_estimators: int = 200,
    n_jobs: int = -1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute unsupervised K-fold structural residuals X_j - E[X_j | X_{-j}].

    Uses only feature columns across train + test (never the competition target).
    """
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    specs = target_specs or {
        "monthly_income": [
            "job_level",
            "job_role",
            "department",
            "total_working_years",
            "years_at_company",
            "age",
            "education_level",
        ],
        "burnout_score": [
            "overtime_hours_per_week",
            "work_mode",
            "commute_minutes",
            "manager_support_score",
            "work_life_balance_score",
            "business_travel_days_per_year",
        ],
        "engagement_score": [
            "manager_support_score",
            "burnout_score",
            "salary_hike_pct",
            "years_since_promotion",
            "work_mode",
            "work_life_balance_score",
        ],
    }

    n_train = len(X_train)
    combined = pd.concat([X_train, X_test], axis=0, ignore_index=True)
    combined_gbdt, _, _ = cast_categoricals_for_gbdt(combined)

    tr_res = pd.DataFrame(index=X_train.index)
    te_res = pd.DataFrame(index=X_test.index)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for target_feat, predictors in specs.items():
        if target_feat not in combined_gbdt.columns:
            continue
        valid_preds = [c for c in predictors if c in combined_gbdt.columns and c != target_feat]
        if not valid_preds:
            continue

        X_pred = combined_gbdt[valid_preds]
        y_feat = combined_gbdt[target_feat].to_numpy(dtype=np.float64)
        oof_hat = np.zeros(len(combined_gbdt), dtype=np.float64)

        for tr_i, va_i in kf.split(X_pred):
            reg = lgb.LGBMRegressor(
                n_estimators=n_estimators,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=n_jobs,
                verbose=-1,
            )
            reg.fit(X_pred.iloc[tr_i], y_feat[tr_i])
            oof_hat[va_i] = reg.predict(X_pred.iloc[va_i])

        resid = (y_feat - oof_hat).astype(np.float32)
        tr_res[f"{target_feat}_struct_resid"] = resid[:n_train]
        te_res[f"{target_feat}_struct_resid"] = resid[n_train:]

    return tr_res, te_res
