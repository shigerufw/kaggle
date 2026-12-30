"""Class-conditional autoregressive network p(x | y) and per-field log-likelihood ratios.

Instead of learning p(y | x) directly, the network predicts every column from the
columns before it plus the label. Comparing the likelihood of a row under y=1 and
y=0 gives one log-likelihood ratio (LLR) per column; by Bayes' rule their sum plus
the prior log-odds is the attrition logit.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from s6e12_attrition.features import GENERATOR_COLUMN_ORDER as DEFAULT_ORDER

MASK_LABEL = 2


def encode_fields(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    order: Sequence[str] = DEFAULT_ORDER,
    *,
    income_bin: int = 100,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return token ids, standardized scalars (train rows then test rows), and cardinalities."""
    X = pd.concat([X_train, X_test], ignore_index=True)
    ids, scalars, cards = [], [], []
    for col in order:
        values = X[col]
        if col == "monthly_income":
            values = values // income_bin
        if pd.api.types.is_numeric_dtype(values):
            v = values.to_numpy(dtype=np.float64)
            uniq, idx = np.unique(v, return_inverse=True)
            scalars.append((v - v.mean()) / max(v.std(), 1e-9))
        else:
            uniq, idx = np.unique(values.astype(str), return_inverse=True)
            scalars.append(np.zeros(len(X)))
        ids.append(idx)
        cards.append(len(uniq))
    return (
        np.column_stack(ids).astype(np.int32),
        np.column_stack(scalars).astype(np.float32),
        cards,
    )


def split_number_tokens(X: pd.DataFrame, order: Sequence[str] = DEFAULT_ORDER) -> pd.DataFrame:
    """Split numbers into coarse and fine tokens, keeping each column's tokens adjacent.

    ``7.6`` becomes ``7`` then ``6``; income 6472 becomes ``12`` (x500), ``9`` (x50), ``22``.
    Rare exact values then share evidence with neighbours through the coarse token,
    while the fine token still sees the exact value. The split is lossless.
    """
    out: dict[str, pd.Series] = {}
    for col in order:
        values = X[col]
        if col == "monthly_income":
            v = values.round().astype(int)
            out[f"{col}__500"] = v // 500
            out[f"{col}__50"] = v % 500 // 50
            out[f"{col}__1"] = v % 50
        elif pd.api.types.is_float_dtype(values):
            tenths = (values * 10).round().astype(int)
            out[f"{col}__int"] = tenths // 10
            out[f"{col}__dec"] = tenths % 10
        else:
            out[col] = values
    return pd.DataFrame(out, index=X.index)


class _CausalBlock(nn.Module):
    """Causal self-attention plus a gated channel MLP, both modulated by the label."""

    def __init__(self, n_fields: int, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(2 * dim, dim)
        self.label = nn.Parameter(torch.zeros(3, n_fields, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x = x + self.label[y]
        q, k, v = (
            self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d)))
        u, g = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(u * F.silu(g)))


class ConditionalFieldNet(nn.Module):
    """Autoregressive p(x_t | x_<t, y) over discretized table columns."""

    def __init__(
        self,
        cards: Sequence[int],
        *,
        dim: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.cards = list(cards)
        n = len(self.cards)
        self.register_buffer("offsets", torch.tensor([0, *np.cumsum(self.cards)[:-1]]).long())
        self.emb = nn.Embedding(int(sum(self.cards)), dim)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.scalar = nn.Parameter(torch.randn(n, dim) * 0.1)
        self.start = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.05)
        self.blocks = nn.ModuleList(
            [_CausalBlock(n, dim, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList([nn.Linear(dim, c) for c in self.cards])

    def field_log_probs(
        self, ids: torch.Tensor, scalars: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """Log-probability of each observed field given earlier fields and ``y``: (B, T)."""
        tok = self.emb(ids + self.offsets) + scalars.unsqueeze(-1) * self.scalar
        x = torch.cat([self.start.expand(len(ids), -1, -1), tok[:, :-1]], dim=1) + self.pos
        for block in self.blocks:
            x = block(x, y)
        x = self.norm(x)
        return torch.stack(
            [
                -F.cross_entropy(head(x[:, t]), ids[:, t], reduction="none")
                for t, head in enumerate(self.heads)
            ],
            dim=1,
        )


State = dict[str, torch.Tensor]


def fit_conditional_net(
    ids: np.ndarray,
    scalars: np.ndarray,
    labels: np.ndarray,
    rows: np.ndarray,
    cards: Sequence[int],
    *,
    init_state: State | None = None,
    epochs: int = 6,
    batch_size: int = 2048,
    lr: float = 2e-3,
    weight_decay: float = 0.02,
    label_dropout: float = 0.1,
    ema_decay: float = 0.995,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = True,
    **net_kwargs: float,
) -> State:
    """Train on ``rows`` for a fixed schedule and return the averaged (EMA) weights.

    ``labels`` holds 0/1, or ``MASK_LABEL`` for rows whose label must stay hidden.
    With every label masked this is unsupervised pretraining of p(x). Passing that
    state as ``init_state`` starts both class embeddings from the masked one.
    """
    from s6e12_attrition.neural import get_best_device

    dev = device or get_best_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids_t = torch.as_tensor(ids, dtype=torch.long, device=dev)
    sc_t = torch.as_tensor(scalars, device=dev)
    lab_t = torch.as_tensor(labels, dtype=torch.long, device=dev)
    net = ConditionalFieldNet(cards, **net_kwargs).to(dev)
    if init_state is not None:
        net.load_state_dict(init_state)
        with torch.no_grad():
            for block in net.blocks:
                block.label[:MASK_LABEL] = block.label[MASK_LABEL]
    params = list(net.parameters())
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    n_batches = len(rows) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=epochs * n_batches, pct_start=0.1
    )
    net.train()
    for epoch in range(epochs):
        t0, total = time.perf_counter(), torch.zeros((), device=dev)
        perm = torch.as_tensor(rng.permutation(rows), device=dev)
        for s in range(n_batches):
            idx = perm[s * batch_size : (s + 1) * batch_size]
            hide = torch.rand(len(idx), device=dev) < label_dropout
            lab = torch.where(hide, MASK_LABEL, lab_t[idx])
            loss = -net.field_log_probs(ids_t[idx], sc_t[idx], lab).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            total += loss.detach()
            with torch.no_grad():
                torch._foreach_lerp_(ema, params, 1.0 - ema_decay)
        if verbose:
            print(
                f"  epoch {epoch + 1}/{epochs} nll/field {total.item() / n_batches:.5f} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    with torch.no_grad():
        for p, e in zip(params, ema):
            p.copy_(e)
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def field_llr(
    state: State,
    ids: np.ndarray,
    scalars: np.ndarray,
    rows: np.ndarray,
    cards: Sequence[int],
    *,
    batch_size: int = 8192,
    device: torch.device | None = None,
    **net_kwargs: float,
) -> np.ndarray:
    """Per-field ``log p(x_t | x_<t, y=1) - log p(x_t | x_<t, y=0)`` for ``rows``."""
    from s6e12_attrition.neural import get_best_device

    dev = device or get_best_device()
    net = ConditionalFieldNet(cards, **net_kwargs).to(dev)
    net.load_state_dict(state)
    net.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            c = rows[start : start + batch_size]
            i = torch.as_tensor(ids[c], dtype=torch.long, device=dev)
            s = torch.as_tensor(scalars[c], device=dev)
            one = torch.ones(len(c), dtype=torch.long, device=dev)
            llr = net.field_log_probs(i, s, one) - net.field_log_probs(i, s, one * 0)
            out.append(llr.float().cpu().numpy())
    return np.concatenate(out)
