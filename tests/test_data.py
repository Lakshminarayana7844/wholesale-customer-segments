import pytest

from wholesale_segments.data import EXPECTED_ROWS, SPEND_COLUMNS, load_data, spend_matrix


def test_load_shape(loaded):
    assert len(loaded) == EXPECTED_ROWS
    for col in SPEND_COLUMNS:
        assert col in loaded.columns


def test_spend_matrix_drops_descriptors(loaded):
    matrix = spend_matrix(loaded)
    assert list(matrix.columns) == SPEND_COLUMNS
    assert "Channel" not in matrix.columns


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")
