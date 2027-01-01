"""Feature preparation: log transform then standardise."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data import spend_matrix


def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Spend is heavily skewed, so compare on a log scale."""
    return np.log1p(spend_matrix(df))


def build_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return the standardised log-spend matrix used for clustering."""
    logged = log_transform(df)
    return StandardScaler().fit_transform(logged)
