from pathlib import Path

import pytest

from wholesale_segments.data import load_data

DATA = Path(__file__).resolve().parents[1] / "data" / "wholesale_customers.csv"


@pytest.fixture(scope="session")
def data_path():
    return DATA


@pytest.fixture(scope="session")
def loaded():
    return load_data(DATA)
