"""Dataset loading and initial schema/missingness inspection helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from s6e12_attrition.config import RAW_DATA_DIR


def load_competition_data(
    raw_dir: Path = RAW_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and sample_submission CSVs from ``raw_dir``."""
    train_path = raw_dir / "train.csv"
    test_path = raw_dir / "test.csv"
    sub_path = raw_dir / "sample_submission.csv"

    for path in (train_path, test_path, sub_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Expected Kaggle file not found: {path}. "
                "Download the competition data into data/raw/ first."
            )

    return pd.read_csv(train_path), pd.read_csv(test_path), pd.read_csv(sub_path)


def summarize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a concise schema, missingness, and cardinality summary table."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
            "pct_missing": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(dropna=True),
        }
    )
