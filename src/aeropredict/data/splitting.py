"""Define engine-disjoint fitting and pseudo-terminal validation partitions."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_engines(
    frame: pd.DataFrame, validation_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate every row of an official training engine to the same partition."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    train, validation = next(splitter.split(frame, groups=frame["unit_id"]))
    return frame.iloc[train].copy(), frame.iloc[validation].copy()


def validation_endpoints(
    validation: pd.DataFrame, bounds: tuple[float, float], seed: int
) -> pd.DataFrame:
    """Select a seeded cutoff within each complete validation trajectory."""
    maximum = validation.groupby("unit_id", sort=True)["cycle"].max()
    fractions = np.random.default_rng(seed).uniform(*bounds, size=len(maximum))
    cutoff = pd.Series(
        np.maximum(1, np.floor(maximum * fractions)).astype(int), index=maximum.index
    )
    endpoints = validation.loc[validation["cycle"].eq(validation["unit_id"].map(cutoff))]
    if len(endpoints) != len(maximum):
        raise ValueError("Each validation engine requires one valid cutoff observation")
    return endpoints.sort_values("unit_id")
