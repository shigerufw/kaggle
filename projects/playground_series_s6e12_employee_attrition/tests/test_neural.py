"""Unit tests for PyTorch TabularResNet and OOF Target Encoding."""

import numpy as np
import pandas as pd
import torch

from s6e12_attrition.features import (
    add_frequency_and_group_features,
    compute_oof_target_encoding,
)
from s6e12_attrition.neural import TabularResNet, train_tabular_resnet_fold


def test_tabular_resnet_forward_and_fold_training() -> None:
    rng = np.random.default_rng(42)
    n_tr, n_va, n_te = 128, 40, 20
    X_num_tr = rng.normal(size=(n_tr, 6)).astype(np.float32)
    X_num_va = rng.normal(size=(n_va, 6)).astype(np.float32)
    X_num_te = rng.normal(size=(n_te, 6)).astype(np.float32)

    X_cat_tr = rng.integers(0, 4, size=(n_tr, 2))
    X_cat_va = rng.integers(0, 4, size=(n_va, 2))
    X_cat_te = rng.integers(0, 4, size=(n_te, 2))

    y_tr = (X_num_tr[:, 0] + 0.5 * X_num_tr[:, 1] > 0).astype(np.float32)
    y_va = (X_num_va[:, 0] + 0.5 * X_num_va[:, 1] > 0).astype(np.float32)

    model = TabularResNet(n_num_features=6, cat_cardinalities=[4, 4], hidden_dim=32, n_blocks=1)
    logits = model(torch.from_numpy(X_num_tr[:8]), torch.from_numpy(X_cat_tr[:8]))
    assert logits.shape == (8,)

    res = train_tabular_resnet_fold(
        X_num_tr,
        X_cat_tr,
        y_tr,
        X_num_va,
        X_cat_va,
        y_va,
        cat_cardinalities=[4, 4],
        X_num_te=X_num_te,
        X_cat_te=X_cat_te,
        hidden_dim=32,
        n_blocks=1,
        batch_size=32,
        epochs=3,
        patience=2,
        device=torch.device("cpu"),
    )
    assert res.val_probs.shape == (n_va,)
    assert res.test_probs is not None
    assert res.test_probs.shape == (n_te,)
    assert 0.0 <= res.best_val_auc <= 1.0


def test_frequency_group_and_oof_target_encoding() -> None:
    rng = np.random.default_rng(7)
    n = 60
    df_tr = pd.DataFrame(
        {
            "job_role": rng.choice(["Eng", "Sales"], size=n),
            "work_mode": rng.choice(["Remote", "Onsite"], size=n),
            "burnout_score": rng.uniform(1, 9, size=n).round(1),
            "engagement_score": rng.uniform(1, 9, size=n).round(1),
            "monthly_income": rng.integers(4000, 12000, size=n),
        }
    )
    df_te = df_tr.iloc[:15].copy()
    y_tr = pd.Series(rng.integers(0, 2, size=n))

    tr_fg, te_fg = add_frequency_and_group_features(df_tr, df_te)
    assert "burnout_score_freq" in tr_fg.columns
    assert "burnout_score_diff_by_job_role" in tr_fg.columns
    assert len(tr_fg) == len(df_tr)
    assert len(te_fg) == len(df_te)

    tr_te, va_te, test_te = compute_oof_target_encoding(
        tr_fg.iloc[:45],
        y_tr.iloc[:45],
        tr_fg.iloc[45:],
        te_fg,
        cols=["job_role", "work_mode"],
        pair_cols=[("job_role", "work_mode")],
        n_inner_splits=3,
    )
    assert "te_job_role" in tr_te.columns
    assert "te_job_role_x_work_mode" in test_te.columns
    assert not tr_te["te_job_role"].isna().any()
    assert not va_te["te_job_role"].isna().any()
