"""Shared test fixtures."""

import pandas as pd
import pytest

from pyra import config
from pyra.data.loader import load_raw_dataset


@pytest.fixture(scope="session")
def real_dataset() -> pd.DataFrame:
    """The real dataset. Tests using it are skipped when the CSV is absent (e.g. in CI)."""
    if not config.get_data_path().is_file():
        pytest.skip("wildfire_events.csv not available")
    return load_raw_dataset()


@pytest.fixture
def sample(real_dataset: pd.DataFrame) -> pd.DataFrame:
    """A small, independent copy that a test may modify freely."""
    return real_dataset.head(50).copy()
