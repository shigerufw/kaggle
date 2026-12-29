"""Validated Kaggle submission export helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from s6e12_attrition.config import OUTPUT_DATA_DIR


def save_submission(
    ids: pd.Series,
    predictions: np.ndarray,
    *,
    target_col: str,
    filename: str = "submission.csv",
    id_col: str = "id",
    output_dir: Path = OUTPUT_DATA_DIR,
) -> Path:
    """Validate and export a Kaggle probability submission CSV."""
    if len(ids) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(ids)} IDs vs {len(predictions)} predictions."
        )
    if np.isnan(predictions).any() or np.isinf(predictions).any():
        raise ValueError("Predictions contain NaN or infinite values.")
    if (predictions < 0.0).any() or (predictions > 1.0).any():
        raise ValueError("Predicted probabilities must lie within [0, 1].")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    submission = pd.DataFrame({id_col: ids.values, target_col: predictions})
    submission.to_csv(out_path, index=False)
    return out_path
