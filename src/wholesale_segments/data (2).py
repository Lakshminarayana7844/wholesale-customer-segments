"""Loading and validating the wholesale customers dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_ROWS = 440
SPEND_COLUMNS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
DESCRIPTOR_COLUMNS = ["Channel", "Region"]
REQUIRED_COLUMNS = SPEND_COLUMNS + DESCRIPTOR_COLUMNS


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the CSV and check the shape and the column set."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, found {len(df)}")
    if (df[SPEND_COLUMNS] < 0).any().any():
        raise ValueError("spend columns must not contain negative values")
    if df[SPEND_COLUMNS].isna().any().any():
        raise ValueError("spend columns must not contain missing values")
    return df


def spend_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the spend columns; Channel and Region describe the client."""
    return df[SPEND_COLUMNS].copy()
