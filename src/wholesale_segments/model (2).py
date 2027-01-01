"""Cluster selection, fitting, stability and segment profiles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .data import DESCRIPTOR_COLUMNS, SPEND_COLUMNS
from .features import build_matrix

K_RANGE = range(2, 9)
RANDOM_STATE = 42


def score_k(X: np.ndarray, k_values=K_RANGE, random_state: int = RANDOM_STATE) -> dict[int, float]:
    """Silhouette score for each candidate number of clusters."""
    scores = {}
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
        scores[k] = round(float(silhouette_score(X, labels)), 4)
    return scores


def choose_k(scores: dict[int, float]) -> int:
    """Pick the k with the best silhouette, lowest k on a tie."""
    best = max(scores.values())
    return min(k for k, v in scores.items() if v == best)


def fit_kmeans(X: np.ndarray, k: int, random_state: int = RANDOM_STATE) -> KMeans:
    return KMeans(n_clusters=k, n_init=25, random_state=random_state).fit(X)


def stability(X: np.ndarray, k: int, rounds: int = 10, random_state: int = RANDOM_STATE) -> float:
    """Mean agreement (ARI) between the full fit and fits on 80% bootstrap samples."""
    base = fit_kmeans(X, k, random_state).labels_
    rng = np.random.default_rng(random_state)
    scores = []
    for _ in range(rounds):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X[idx])
        scores.append(adjusted_rand_score(base[idx], labels))
    return round(float(np.mean(scores)), 4)


def compare_gmm(X: np.ndarray, k: int, random_state: int = RANDOM_STATE) -> dict:
    """A second method on the same k, for an honest comparison."""
    gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=random_state, n_init=3)
    labels = gmm.fit_predict(X)
    return {
        "method": "gaussian mixture, full covariance",
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "bic": round(float(gmm.bic(X)), 1),
    }


def segment_profiles(df: pd.DataFrame, labels: np.ndarray) -> list[dict]:
    """Median spend and channel mix per segment, on the original scale."""
    frame = df.copy()
    frame["segment"] = labels
    rows = []
    for segment, group in frame.groupby("segment"):
        row = {
            "segment": int(segment),
            "clients": int(len(group)),
            "share": round(float(len(group) / len(frame)), 4),
        }
        for col in SPEND_COLUMNS:
            row[f"median_{col}"] = int(group[col].median())
        row["retail_share"] = round(float((group["Channel"] == 2).mean()), 4)
        rows.append(row)
    return sorted(rows, key=lambda r: r["segment"])


def run(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> dict:
    X = build_matrix(df)
    scores = score_k(X, random_state=random_state)
    k = choose_k(scores)
    model = fit_kmeans(X, k, random_state)
    labels = model.labels_

    metrics = {
        "clients": int(len(df)),
        "k_chosen": int(k),
        "silhouette_by_k": scores,
        "silhouette": scores[k],
        "inertia": round(float(model.inertia_), 1),
        "stability_ari": stability(X, k, random_state=random_state),
        "comparison": compare_gmm(X, k, random_state=random_state),
        "segments": segment_profiles(df, labels),
    }
    metrics["descriptor_columns_used_for_profiling_only"] = DESCRIPTOR_COLUMNS
    return metrics


def save_metrics(metrics: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path
