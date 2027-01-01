import json

from wholesale_segments.features import build_matrix
from wholesale_segments.model import (
    choose_k,
    run,
    save_metrics,
    score_k,
    segment_profiles,
    stability,
)


def test_scores_and_choice(loaded):
    X = build_matrix(loaded)
    scores = score_k(X)
    assert set(scores) == set(range(2, 9))
    assert all(-1 <= v <= 1 for v in scores.values())
    assert choose_k(scores) in scores


def test_choose_k_prefers_lowest_on_tie():
    assert choose_k({2: 0.5, 3: 0.5, 4: 0.1}) == 2


def test_stability_is_high(loaded):
    X = build_matrix(loaded)
    assert stability(X, 2, rounds=3) > 0.8


def test_profiles_cover_all_clients(loaded):
    X = build_matrix(loaded)
    from wholesale_segments.model import fit_kmeans

    labels = fit_kmeans(X, 3).labels_
    profiles = segment_profiles(loaded, labels)
    assert len(profiles) == 3
    assert sum(p["clients"] for p in profiles) == len(loaded)
    assert abs(sum(p["share"] for p in profiles) - 1) < 1e-3  # shares are rounded to 4 places


def test_run_end_to_end(loaded):
    metrics = run(loaded)
    assert 2 <= metrics["k_chosen"] <= 8
    assert metrics["silhouette"] > 0.2
    assert metrics["stability_ari"] > 0.5
    assert len(metrics["segments"]) == metrics["k_chosen"]


def test_save_metrics(tmp_path):
    path = save_metrics({"a": 1}, tmp_path / "m.json")
    assert json.loads(path.read_text()) == {"a": 1}
