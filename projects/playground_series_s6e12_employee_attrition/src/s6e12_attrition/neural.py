"""PyTorch Tabular ResNet + TabM Multi-Head Ensemble with Discrete & Periodic Embeddings."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def get_best_device() -> torch.device:
    """Select Apple Silicon MPS, CUDA, or CPU automatically."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def encode_discrete_tokens_for_nn(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    token_cols: list[str],
    min_frequency: int = 15,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Map categorical & discrete numeric columns to integer token IDs for nn.Embedding.

    Rare tokens (< min_frequency in train) and unseen test tokens map to the
    reserved <UNK> index ``card`` (one past the last valid token ID).
    """
    tr_arrays: list[np.ndarray] = []
    te_arrays: list[np.ndarray] = []
    cardinalities: list[int] = []

    for col in token_cols:
        if col not in X_train.columns:
            continue
        s_tr = X_train[col].astype(str)
        s_te = X_test[col].astype(str)

        counts = s_tr.value_counts()
        kept = counts[counts >= min_frequency].index.tolist()
        vocab = {tok: idx for idx, tok in enumerate(kept)}
        unk_id = len(vocab)

        tr_ids = s_tr.map(vocab).fillna(unk_id).to_numpy(dtype=np.int64)
        te_ids = s_te.map(vocab).fillna(unk_id).to_numpy(dtype=np.int64)

        tr_arrays.append(tr_ids)
        te_arrays.append(te_ids)
        cardinalities.append(unk_id)

    if not tr_arrays:
        return (
            np.zeros((len(X_train), 0), dtype=np.int64),
            np.zeros((len(X_test), 0), dtype=np.int64),
            [],
        )

    return np.column_stack(tr_arrays), np.column_stack(te_arrays), cardinalities


class PeriodicNumericalEmbedding(nn.Module):
    """Learnable Fourier/Periodic embeddings for continuous tabular features."""

    def __init__(self, n_num_features: int, n_frequencies: int = 8, sigma: float = 0.5) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(
            torch.randn(n_num_features, n_frequencies) * sigma
        )

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * np.pi * x_num.unsqueeze(-1) * self.coefficients.unsqueeze(0)
        emb = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return emb.flatten(start_dim=1)


class ResNetBlock(nn.Module):
    """Pre-norm residual block for tabular deep learning."""

    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    """Tabular ResNet with Discrete Entity Embeddings, Periodic Embeddings & TabM Multi-Heads."""

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        *,
        n_frequencies: int = 8,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.n_heads = max(1, int(n_heads))
        self.use_periodic = n_frequencies > 0 and n_num_features > 0
        self.num_emb = (
            PeriodicNumericalEmbedding(n_num_features, n_frequencies=n_frequencies)
            if self.use_periodic
            else None
        )

        self.cat_embeddings = nn.ModuleList()
        cat_emb_dim_total = 0
        for card in cat_cardinalities:
            emb_dim = min(32, max(4, round(1.6 * (card**0.56))))
            self.cat_embeddings.append(nn.Embedding(card + 1, emb_dim))
            cat_emb_dim_total += emb_dim

        num_in_dim = n_num_features * (1 + (2 * n_frequencies if self.use_periodic else 0))
        total_in_dim = num_in_dim + cat_emb_dim_total

        # TabM-inspired per-head input feature adapters: (K, total_in_dim)
        self.head_adapters = nn.Parameter(
            torch.ones(self.n_heads, total_in_dim)
            + 0.05 * torch.randn(self.n_heads, total_in_dim)
        )

        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [ResNetBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.norm_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Separate linear prediction weight per head: (K, hidden_dim) + bias (K,)
        self.head_weights = nn.Parameter(
            torch.randn(self.n_heads, hidden_dim) * (hidden_dim**-0.5)
        )
        self.head_bias = nn.Parameter(torch.zeros(self.n_heads))

    def forward_all_heads(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Return logits for all TabM heads with shape ``(B, K)``."""
        parts = [x_num]
        if self.num_emb is not None:
            parts.append(self.num_emb(x_num))
        if len(self.cat_embeddings) > 0:
            for idx, emb_layer in enumerate(self.cat_embeddings):
                parts.append(emb_layer(x_cat[:, idx]))

        x_concat = torch.cat(parts, dim=1)  # (B, D)
        # Broadcast across K heads: (B, K, D)
        x_k = x_concat.unsqueeze(1) * self.head_adapters.unsqueeze(0)
        h = self.input_proj(x_k)
        for block in self.blocks:
            h = block(h)
        h = self.norm_out(h)  # (B, K, H)
        logits = (h * self.head_weights.unsqueeze(0)).sum(dim=-1) + self.head_bias.unsqueeze(0)
        return logits

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Return mean logit across all heads with shape ``(B,)``."""
        return self.forward_all_heads(x_num, x_cat).mean(dim=1)


@dataclass
class FoldTrainResult:
    """Outputs from training one CV fold of TabularResNet."""

    val_probs: np.ndarray
    test_probs: np.ndarray | None
    best_val_auc: float
    best_epoch: int
    history: list[dict[str, float]]


def _predict_probs(
    model: TabularResNet,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    ds = TensorDataset(
        torch.as_tensor(x_num, dtype=torch.float32),
        torch.as_tensor(x_cat, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for bx_num, bx_cat in loader:
            head_logits = model.forward_all_heads(bx_num.to(device), bx_cat.to(device))
            # Average probabilities across all K TabM heads
            probs = torch.sigmoid(head_logits).mean(dim=1)
            preds.append(probs.cpu().numpy())
    return np.concatenate(preds, axis=0)


def _average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Compute element-wise mean of top-k checkpoint state dicts (SWA)."""
    avg = copy.deepcopy(states[0])
    if len(states) == 1:
        return avg
    for key in avg:
        if torch.is_floating_point(avg[key]):
            stacked = torch.stack([s[key].float() for s in states], dim=0)
            avg[key] = stacked.mean(dim=0).to(avg[key].dtype)
    return avg


def train_tabular_resnet_fold(
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_num_va: np.ndarray,
    X_cat_va: np.ndarray,
    y_va: np.ndarray,
    *,
    cat_cardinalities: list[int],
    X_num_te: np.ndarray | None = None,
    X_cat_te: np.ndarray | None = None,
    n_frequencies: int = 8,
    hidden_dim: int = 256,
    n_blocks: int = 3,
    dropout: float = 0.2,
    n_heads: int = 8,
    label_smoothing: float = 0.005,
    swa_top_k: int = 3,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 2048,
    epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: torch.device | None = None,
) -> FoldTrainResult:
    """Train one fold of TabM TabularResNet with label smoothing & top-k SWA."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or get_best_device()

    model = TabularResNet(
        n_num_features=X_num_tr.shape[1],
        cat_cardinalities=cat_cardinalities,
        n_frequencies=n_frequencies,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
        n_heads=n_heads,
    ).to(dev)

    train_ds = TensorDataset(
        torch.as_tensor(X_num_tr, dtype=torch.float32),
        torch.as_tensor(X_cat_tr, dtype=torch.long),
        torch.as_tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    best_auc = -1.0
    best_epoch = 0
    top_checkpoints: list[tuple[float, dict[str, torch.Tensor]]] = []
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for bx_num, bx_cat, by in train_loader:
            bx_num = bx_num.to(dev)
            bx_cat = bx_cat.to(dev)
            by_smooth = by.to(dev) * (1.0 - label_smoothing) + 0.5 * label_smoothing

            optimizer.zero_grad(set_to_none=True)
            head_logits = model.forward_all_heads(bx_num, bx_cat)  # (B, K)
            targets_k = by_smooth.unsqueeze(1).expand_as(head_logits)
            loss = criterion(head_logits, targets_k)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(by)
            n_samples += len(by)

        scheduler.step()
        train_loss = running_loss / max(1, n_samples)
        val_probs = _predict_probs(
            model, X_num_va, X_cat_va, batch_size=batch_size * 2, device=dev
        )
        val_auc = float(roc_auc_score(y_va, val_probs))
        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_auc": val_auc})

        # Keep top-k checkpoints for SWA
        if len(top_checkpoints) < max(1, swa_top_k) or val_auc > top_checkpoints[-1][0]:
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_checkpoints.append((val_auc, state_cpu))
            top_checkpoints.sort(key=lambda pair: pair[0], reverse=True)
            top_checkpoints = top_checkpoints[: max(1, swa_top_k)]

        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Load SWA-averaged weights (fallback to single best if SWA does not improve val AUC)
    swa_state = _average_state_dicts([s for _, s in top_checkpoints])
    model.load_state_dict({k: v.to(dev) for k, v in swa_state.items()})
    swa_val_probs = _predict_probs(
        model, X_num_va, X_cat_va, batch_size=batch_size * 2, device=dev
    )
    swa_auc = float(roc_auc_score(y_va, swa_val_probs))

    if swa_auc >= top_checkpoints[0][0]:
        final_val_probs = swa_val_probs
    else:
        model.load_state_dict({k: v.to(dev) for k, v in top_checkpoints[0][1].items()})
        final_val_probs = _predict_probs(
            model, X_num_va, X_cat_va, batch_size=batch_size * 2, device=dev
        )

    final_test_probs = None
    if X_num_te is not None and X_cat_te is not None:
        final_test_probs = _predict_probs(
            model, X_num_te, X_cat_te, batch_size=batch_size * 2, device=dev
        )

    return FoldTrainResult(
        val_probs=final_val_probs,
        test_probs=final_test_probs,
        best_val_auc=float(roc_auc_score(y_va, final_val_probs)),
        best_epoch=best_epoch,
        history=history,
    )
