import numpy as np

from wholesale_segments.features import build_matrix, log_transform


def test_log_transform_is_smaller(loaded):
    logged = log_transform(loaded)
    assert (logged >= 0).all().all()
    assert logged.max().max() < 12


def test_matrix_is_standardised(loaded):
    X = build_matrix(loaded)
    assert X.shape == (len(loaded), 6)
    assert np.isfinite(X).all()
    assert abs(X.mean()) < 1e-6
    assert abs(X.std() - 1) < 1e-6
