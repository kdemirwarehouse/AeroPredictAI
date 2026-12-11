"""Shared synthetic fixtures."""

import numpy as np
import pandas as pd
import pytest

from aeropredict.data.ingestion import COLUMNS


@pytest.fixture
def fleet():
    """Return a factory for a small random fleet of complete run-to-failure engines."""

    def build(units: int = 6, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rows = []
        for unit in range(1, units + 1):
            for cycle in range(1, int(rng.integers(40, 60)) + 1):
                rows.append((unit, cycle, 0, 0, 100, 5.0, *rng.normal(size=20)))
        return pd.DataFrame(rows, columns=COLUMNS)

    return build
