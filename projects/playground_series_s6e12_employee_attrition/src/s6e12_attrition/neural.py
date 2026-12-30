"""PyTorch Tabular ResNet with Periodic Numeric & Categorical Entity Embeddings."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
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


class PeriodicNumericalEmbedding(nn.Module):
    """Learnable Fourier/Periodic embeddings for continuous tabular features."""

    def __init__(self, n_num_features: int, n_frequencies: int = 8, sigma: float = 0.5) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(
            torch.randn(n_num_features, n_frequencies) * sigma
        )

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: (B, F) -> proj: (B, F, K) -> sin/cos: (B, F * 2K)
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
    """Tabular ResNet combining Periodic numeric embeddings & entity embeddings."""

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        *,
        n_frequencies: int = 8,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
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

        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [ResNetBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num]
        if self.num_emb is not None:
            parts.append(self.num_emb(x_num))
        if len(self.cat_embeddings) > 0:
            for idx, emb_layer in enumerate(self.cat_embeddings):
                parts.append(emb_layer(x_cat[:, idx]))
        h = self.input_proj(torch.cat(parts, dim=1))
        for block in self.blocks:
            h = block(h)
        return self.head(h).squeeze(-1)


@dataclass
class FoldTrainResult:
    """Outputs from training one CV fold of TabularResNet."""

    val_probs: np.ndarray
    test_probs: np.ndarray | None
    best_val_auc: float
    best_epoch: int
    history: list[dict[str, float]]


def _predict_probs(
    model: nn.Module,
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
            logits = model(bx_num.to(device), bx_cat.to(device))
            preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds, axis=0)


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
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 2048,
    epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: torch.device | None = None,
) -> FoldTrainResult:
    """Train one fold of TabularResNet with AdamW, CosineAnnealingLR, and early stopping."""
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
    ).to(dev)

    train_ds = TensorDataset(
        torch.as_tensor(X_num_tr, dtype=torch.float32),
        torch.as_tensor(X_cat_tr, dtype=torch.long),
        torch.as_tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for bx_num, bx_cat, by in train_loader:
            bx_num = bx_num.to(dev)
            bx_cat = bx_cat.to(dev)
            by = by.to(dev)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx_num, bx_cat)
            loss = criterion(logits, by)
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

        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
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
