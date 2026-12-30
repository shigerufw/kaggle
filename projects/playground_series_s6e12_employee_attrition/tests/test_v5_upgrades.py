"""Unit tests for v5 hierarchical encoding, nested GLM, stack gate, and p(x|y) network."""

from pathlib import Path

import numpy as np
import torch

from s6e12_attrition.conditional import (
    DEFAULT_ORDER,
    MASK_LABEL,
    ConditionalFieldNet,
    encode_fields,
    field_llr,
    fit_conditional_net,
    split_number_tokens,
)
from s6e12_attrition.ensembling import run_ridge_logit_stacker, stack_gate
from s6e12_attrition.hier_encoding import build_hier_inputs, hierarchical_te_fold
from s6e12_attrition.modeling import run_fold_predictor_cv
from s6e12_attrition.preprocessing import make_stratified_kfold
from s6e12_attrition.staircase import nested_staircase_logits_fold
from tests.test_v3_upgrades import _make_v3_synthetic_df


def test_hierarchical_te_ignores_validation_labels_and_aligns_test() -> None:
    X, y = _make_v3_synthetic_df(n=200)
    y = y.to_numpy()
    base_tr, base_te, codes = build_hier_inputs(X, X.head(30))
    assert list(base_tr.columns) == list(base_te.columns)
    tr, va = next(make_stratified_kfold().split(X, y))
    a = hierarchical_te_fold(codes, y, tr, va)
    flipped = y.copy()
    flipped[va] = 1 - flipped[va]
    b = hierarchical_te_fold(codes, flipped, tr, va)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left.to_numpy(), right.to_numpy())
    assert [len(f) for f in a] == [len(tr), len(va), 30]
    assert np.isfinite(np.concatenate([f.to_numpy() for f in a])).all()
    # Test rows are copies of train rows 0-29: validation copies must match exactly.
    shared = [i for i, row in enumerate(va) if row < 30]
    np.testing.assert_allclose(a[1].to_numpy()[shared], a[2].to_numpy()[va[shared]])


def test_unseen_value_falls_back_to_bin_rate() -> None:
    X, y = _make_v3_synthetic_df(n=200)
    X_te = X.head(1).assign(department="Unseen")
    _, _, codes = build_hier_inputs(X, X_te)
    tr, va = next(make_stratified_kfold().split(X, y))
    te = hierarchical_te_fold(codes, y.to_numpy(), tr, va)[2]
    prior = y.to_numpy()[tr].mean()
    np.testing.assert_allclose(te["te_department"], np.log(prior / (1 - prior)), rtol=1e-5)


def test_nested_glm_ignores_validation_labels() -> None:
    X, y = _make_v3_synthetic_df(n=200)
    tr, va = next(make_stratified_kfold().split(X, y))
    flipped = y.copy()
    flipped.iloc[va] = 1 - flipped.iloc[va]
    a = nested_staircase_logits_fold(X, y, X.head(10), tr, va, min_frequency=2)
    b = nested_staircase_logits_fold(X, flipped, X.head(10), tr, va, min_frequency=2)
    for left, right in zip(a, b):
        np.testing.assert_allclose(left, right)


def test_ridge_stack_and_gate() -> None:
    rng = np.random.default_rng(0)
    s1, s2 = rng.normal(size=(2, 4000))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(s1 + s2)))).astype(int)

    def p(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    res = run_ridge_logit_stacker({"a": p(s1)}, {"a": p(s1[:50])}, y, l2=1.0)
    assert res.test_probs.shape == (50,)
    assert stack_gate({"a": p(s1)}, {"b": p(s2)}, y, l2=1.0)[0]
    assert not stack_gate({"a": p(s1)}, {"b": p(rng.normal(size=4000))}, y, l2=1.0)[0]


def test_fold_predictor_cv_saves_outputs(tmp_path: Path) -> None:
    y = np.tile([0, 0, 1], 40)
    res = run_fold_predictor_cv(
        lambda fold, tr, va: (y[va] * 2.0 - 1, np.zeros(7)), y, 7,
        run_name="toy", model_family="t", feature_set="t", stage="t",
        output_dir=tmp_path, log_to_mlflow=False,
    )  # fmt: skip
    assert res.oof_roc_auc == 1.0
    assert np.load(tmp_path / "test_toy.npy").shape == (7,)


def test_conditional_net_is_causal_and_trains() -> None:
    X, y = _make_v3_synthetic_df(n=160)
    order = [c for c in DEFAULT_ORDER if c in X.columns]
    ids, scalars, cards = encode_fields(X, X.head(20), order)
    net = ConditionalFieldNet(cards, dim=16, n_layers=2, n_heads=2).eval()
    a, s = torch.as_tensor(ids[:8]).long(), torch.as_tensor(scalars[:8])
    lab = torch.ones(8, dtype=torch.long)
    b, s2 = a.clone(), s.clone()
    b[:, -1], s2[:, -1] = 0, 9.0  # changing the last field must not affect earlier ones
    with torch.no_grad():
        torch.testing.assert_close(
            net.field_log_probs(a, s, lab)[:, :-1], net.field_log_probs(b, s2, lab)[:, :-1]
        )
    kw = {"dim": 16, "n_layers": 1, "n_heads": 2, "device": torch.device("cpu")}
    hidden = np.full(len(ids), MASK_LABEL)
    fit = {"epochs": 1, "batch_size": 32, "verbose": False, **kw}
    pre = fit_conditional_net(ids, scalars, hidden, np.arange(180), cards, **fit)
    labels = np.r_[y.to_numpy(), hidden[160:]]
    state = fit_conditional_net(
        ids, scalars, labels, np.arange(120), cards, init_state=pre, **fit
    )
    llr = field_llr(state, ids, scalars, np.arange(120, 180), cards, **kw)
    assert llr.shape == (60, len(order)) and np.isfinite(llr).all() and llr.std() > 0


def test_split_number_tokens_is_lossless_and_keeps_order() -> None:
    X, _ = _make_v3_synthetic_df(200)
    order = ["burnout_score", "job_role", "monthly_income"]
    tokens = split_number_tokens(X, order)
    assert list(tokens.columns) == [
        "burnout_score__int",
        "burnout_score__dec",
        "job_role",
        "monthly_income__500",
        "monthly_income__50",
        "monthly_income__1",
    ]
    burnout = tokens["burnout_score__int"] + tokens["burnout_score__dec"] / 10
    np.testing.assert_allclose(burnout, X["burnout_score"].round(1))
    income = (
        tokens["monthly_income__500"] * 500
        + tokens["monthly_income__50"] * 50
        + tokens["monthly_income__1"]
    )
    np.testing.assert_array_equal(income, X["monthly_income"].round().astype(int))
