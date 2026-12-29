"""Unit tests for v3 generator features, Staircase GLM, TabM ResNet, and ensembling."""

import numpy as np
import pandas as pd
import torch

from s6e12_attrition.ensembling import (
    hill_climb_oof_weights,
    run_gbdt_meta_stacker,
    run_logit_meta_stacker,
)
from s6e12_attrition.features import (
    add_v3_generator_and_consistency_features,
    build_staircase_token_frame,
    compute_dual_smoothing_te,
    compute_structural_residuals,
)
from s6e12_attrition.neural import (
    TabularResNet,
    encode_discrete_tokens_for_nn,
    train_tabular_resnet_fold,
)
from s6e12_attrition.staircase import run_staircase_ohe_glm_cv


def _make_v3_synthetic_df(n: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(22, 55, size=n),
            "job_level": rng.integers(1, 5, size=n),
            "monthly_income": rng.choice([4200, 6500, 9100, 12500], size=n),
            "stock_option_level": rng.integers(0, 4, size=n),
            "salary_hike_pct": np.round(rng.uniform(8.0, 20.0, size=n), 1),
            "years_at_company": np.round(rng.uniform(0.0, 12.0, size=n), 1),
            "total_working_years": np.round(rng.uniform(1.0, 20.0, size=n), 1),
            "years_since_promotion": np.round(rng.uniform(0.0, 6.0, size=n), 1),
            "overtime_hours_per_week": np.round(rng.uniform(0.0, 18.0, size=n), 1),
            "commute_minutes": rng.integers(0, 65, size=n),
            "business_travel_days_per_year": rng.integers(0, 30, size=n),
            "manager_support_score": np.round(rng.uniform(1.0, 10.0, size=n), 1),
            "burnout_score": np.round(rng.uniform(1.0, 10.0, size=n), 1),
            "engagement_score": np.round(rng.uniform(1.0, 10.0, size=n), 1),
            "work_life_balance_score": np.round(rng.uniform(1.0, 10.0, size=n), 1),
            "last_review_score": np.round(rng.uniform(5.0, 10.0, size=n), 1),
            "perceived_ai_job_risk": np.round(rng.uniform(1.0, 10.0, size=n), 1),
            "performance_rating": rng.integers(2, 6, size=n),
            "department": rng.choice(["Engineering", "Sales", "Operations"], size=n),
            "job_role": rng.choice(["SWE", "AE", "PM"], size=n),
            "education_level": rng.choice(["Bachelors", "Masters"], size=n),
            "work_mode": rng.choice(["Onsite", "Hybrid", "Remote"], size=n),
        }
    )
    # Inject known integer/clamped/inconsistent rows
    df.loc[0, "burnout_score"] = 10.0
    df.loc[0, "years_at_company"] = 2.0
    df.loc[0, "years_since_promotion"] = 5.0
    df.loc[1, "age"] = 22
    df.loc[1, "total_working_years"] = 10.0

    logits = 0.6 * (df["burnout_score"] - df["engagement_score"]) + (df["work_mode"] == "Onsite") * 0.9
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.random(n) < probs).astype(int), name="attrition")
    return df, y


def test_v3_generator_and_consistency_features() -> None:
    df, _ = _make_v3_synthetic_df(40)
    out = add_v3_generator_and_consistency_features(df)

    assert "n_int_floats" in out.columns
    assert "burnout_score_is_int" in out.columns
    assert "burnout_score_tenths" in out.columns
    assert out.loc[0, "burnout_score_is_int"] == 1
    assert out.loc[0, "n_scores_at_10"] >= 1
    assert out.loc[0, "promo_exceeds_tenure_flag"] == 1
    assert out.loc[1, "impossible_start_age_flag"] == 1


def test_staircase_tokens_and_ohe_glm_cv() -> None:
    df, y = _make_v3_synthetic_df(120)
    X_tr, y_tr = df.iloc[:90].copy(), y.iloc[:90].copy()
    X_te = df.iloc[90:].copy()

    tok = build_staircase_token_frame(X_tr)
    assert "burnout_score_floor" in tok.columns
    assert "work_mode__department" in tok.columns

    res = run_staircase_ohe_glm_cv(
        X_tr, y_tr, X_te, c_reg=0.1, min_frequency=2, n_splits=3, random_state=42
    )
    assert res.oof_probs.shape == (len(X_tr),)
    assert res.test_probs.shape == (len(X_te),)
    assert res.oof_logits.shape == (len(X_tr),)
    assert 0.5 <= res.oof_roc_auc <= 1.0
    assert res.n_ohe_features > 0


def test_dual_smoothing_te_and_structural_residuals() -> None:
    df, y = _make_v3_synthetic_df(120)
    X_tr, y_tr = df.iloc[:80].copy(), y.iloc[:80].copy()
    X_va = df.iloc[80:100].copy()
    X_te = df.iloc[100:].copy()

    tr_te, va_te, te_te = compute_dual_smoothing_te(
        X_tr, y_tr, X_va, X_te, col="monthly_income", smoothings=(10.0, 50.0), n_inner_splits=3
    )
    assert {"te_monthly_income_m10", "te_monthly_income_m50"}.issubset(tr_te.columns)
    assert not va_te["te_monthly_income_m10"].isna().any()
    assert not te_te["te_monthly_income_m50"].isna().any()

    tr_res, te_res = compute_structural_residuals(
        X_tr, X_te, n_splits=2, n_estimators=20, n_jobs=1
    )
    assert "monthly_income_struct_resid" in tr_res.columns
    assert len(tr_res) == len(X_tr)
    assert len(te_res) == len(X_te)


def test_discrete_token_encoding_and_tabm_resnet() -> None:
    df, y = _make_v3_synthetic_df(100)
    X_tr, X_te = df.iloc[:80].copy(), df.iloc[80:].copy()

    tr_ids, te_ids, cards = encode_discrete_tokens_for_nn(
        X_tr, X_te, token_cols=["work_mode", "monthly_income"], min_frequency=3
    )
    assert tr_ids.shape == (80, 2)
    assert te_ids.shape == (20, 2)
    assert all(c >= 1 for c in cards)

    rng = np.random.default_rng(42)
    X_num_tr = rng.normal(size=(80, 5)).astype(np.float32)
    X_num_va = rng.normal(size=(20, 5)).astype(np.float32)
    y_tr_np = y.iloc[:80].to_numpy(dtype=np.float32)
    y_va_np = y.iloc[80:].to_numpy(dtype=np.float32)

    model = TabularResNet(n_num_features=5, cat_cardinalities=cards, hidden_dim=32, n_blocks=1, n_heads=4)
    head_logits = model.forward_all_heads(torch.from_numpy(X_num_tr[:8]), torch.from_numpy(tr_ids[:8]))
    assert head_logits.shape == (8, 4)

    res = train_tabular_resnet_fold(
        X_num_tr,
        tr_ids,
        y_tr_np,
        X_num_va,
        te_ids,
        y_va_np,
        cat_cardinalities=cards,
        X_num_te=X_num_va,
        X_cat_te=te_ids,
        hidden_dim=32,
        n_blocks=1,
        n_heads=4,
        swa_top_k=2,
        label_smoothing=0.005,
        batch_size=32,
        epochs=3,
        patience=2,
        device=torch.device("cpu"),
    )
    assert res.val_probs.shape == (20,)
    assert res.test_probs is not None
    assert 0.0 <= res.best_val_auc <= 1.0


def test_hill_climbing_and_meta_stackers() -> None:
    rng = np.random.default_rng(123)
    n_tr, n_te = 200, 50
    signal = rng.normal(size=n_tr)
    y = (signal + rng.normal(scale=0.8, size=n_tr) > 0).astype(int)

    p1 = 1.0 / (1.0 + np.exp(-(signal + rng.normal(scale=0.5, size=n_tr))))
    p2 = 1.0 / (1.0 + np.exp(-(signal + rng.normal(scale=0.6, size=n_tr))))
    p3 = rng.uniform(0.1, 0.9, size=n_tr)

    oof_dict = {"m1": p1, "m2": p2, "noise": p3}
    test_dict = {
        "m1": rng.uniform(0.1, 0.9, size=n_te),
        "m2": rng.uniform(0.1, 0.9, size=n_te),
        "noise": rng.uniform(0.1, 0.9, size=n_te),
    }

    hc = hill_climb_oof_weights(oof_dict, test_dict, y, use_logits=True, max_steps=10)
    assert abs(sum(hc.weights.values()) - 1.0) < 1e-6
    assert hc.weights["m1"] + hc.weights["m2"] > hc.weights["noise"]

    logit_res = run_logit_meta_stacker(oof_dict, test_dict, y, n_splits=3)
    assert logit_res.oof_probs.shape == (n_tr,)
    assert logit_res.test_probs.shape == (n_te,)
    assert logit_res.oof_roc_auc > 0.75

    gbdt_res = run_gbdt_meta_stacker(oof_dict, test_dict, y, n_splits=3, n_jobs=1)
    assert gbdt_res.oof_probs.shape == (n_tr,)
    assert gbdt_res.test_probs.shape == (n_te,)
