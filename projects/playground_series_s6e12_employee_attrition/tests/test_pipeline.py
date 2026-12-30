"""Tests for data, features, preprocessing, modeling, evaluation, and submission."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from s6e12_attrition.data import summarize_dataframe
from s6e12_attrition.evaluation import compute_binary_metrics
from s6e12_attrition.features import (
    cast_categoricals_for_gbdt,
    encode_target,
    engineer_features,
    split_features_and_target,
)
from s6e12_attrition.modeling import run_stratified_cv
from s6e12_attrition.preprocessing import build_tabular_preprocessor
from s6e12_attrition.submission import save_submission


def _make_synthetic_df(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    age = rng.integers(22, 60, size=n_rows)
    income = rng.normal(70_000, 15_000, size=n_rows)
    dept = rng.choice(["Sales", "R&D", "HR"], size=n_rows)
    logits = -0.05 * (age - 35) - 0.00004 * (income - 70_000) + (dept == "Sales") * 0.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (rng.random(n_rows) < probs).astype(int)
    return pd.DataFrame(
        {
            "id": np.arange(n_rows),
            "age": age,
            "income": income,
            "department": dept,
            "attrition": target,
        }
    )


def test_summarize_and_split() -> None:
    df = _make_synthetic_df()
    summary = summarize_dataframe(df)
    assert list(summary.columns) == ["dtype", "n_missing", "pct_missing", "n_unique"]

    X, y = split_features_and_target(df, target_col="attrition", id_col="id")
    assert "id" not in X.columns
    assert "attrition" not in X.columns
    assert len(X) == len(y) == len(df)


def test_stratified_cv_and_evaluation(tmp_path: Path) -> None:
    df = _make_synthetic_df(100)
    X, y = split_features_and_target(df, target_col="attrition")
    X_test = X.iloc[:15].copy()

    pipe = Pipeline(
        steps=[
            ("prep", build_tabular_preprocessor(X, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    res = run_stratified_cv(
        pipe,
        X,
        y,
        X_test=X_test,
        n_splits=3,
        log_to_mlflow=False,
    )
    assert len(res.fold_scores) == 3
    assert res.oof_predictions.shape == (len(X),)
    assert res.test_predictions is not None
    assert res.test_predictions.shape == (len(X_test),)

    metrics = compute_binary_metrics(y.to_numpy(), res.oof_predictions)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0

    sub_path = save_submission(
        pd.Series(np.arange(len(X_test))),
        res.test_predictions,
        target_col="attrition",
        output_dir=tmp_path,
    )
    assert sub_path.exists()
    loaded = pd.read_csv(sub_path)
    assert list(loaded.columns) == ["id", "attrition"]
    assert len(loaded) == len(X_test)


def test_save_submission_rejects_invalid_probabilities(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        save_submission(
            pd.Series([0, 1]),
            np.array([0.2, 1.5]),
            target_col="attrition",
            output_dir=tmp_path,
        )


def test_encode_target_and_engineer_features() -> None:
    y = encode_target(pd.Series(["No", "Yes", "No", "Yes"]))
    assert y.tolist() == [0, 1, 0, 1]

    raw = pd.DataFrame(
        {
            "monthly_income": [6000, 9000],
            "job_level": [2, 3],
            "years_at_company": [4.0, 6.0],
            "total_working_years": [8.0, 10.0],
            "years_since_promotion": [1.0, 3.0],
            "num_prior_companies": [2, 1],
            "burnout_score": [6.0, 3.0],
            "engagement_score": [4.0, 8.0],
            "work_life_balance_score": [5.0, 7.0],
            "manager_support_score": [5.5, 8.5],
            "overtime_hours_per_week": [10.0, 2.0],
            "commute_minutes": [45, 15],
            "business_travel_days_per_year": [12, 0],
            "perceived_ai_job_risk": [6.0, 2.0],
            "uses_ai_tools_at_work": [True, False],
            "last_review_score": [8.0, 9.0],
            "performance_rating": [4, 5],
            "department": ["Sales", "Engineering"],
            "job_role": ["Account Executive", "Software Engineer"],
        }
    )
    eng = engineer_features(raw)
    assert "burnout_minus_engagement" in eng.columns
    assert "dept_x_role" in eng.columns
    assert eng["burnout_minus_engagement"].tolist() == [2.0, -5.0]

    tr_gbdt, _, cat_cols = cast_categoricals_for_gbdt(eng)
    assert "dept_x_role" in cat_cols
    assert str(tr_gbdt["dept_x_role"].dtype) == "category"
    assert pd.api.types.is_integer_dtype(tr_gbdt["uses_ai_tools_at_work"])
