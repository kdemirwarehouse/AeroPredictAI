"""Define engine-disjoint fitting and pseudo-terminal validation partitions."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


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


def repeated_group_folds(
    frame: pd.DataFrame, n_folds: int, n_repeats: int, seed: int
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(repeat, fold, fitting_ids, validation_ids)`` engine partitions.

    Each repeat runs a shuffled ``GroupKFold`` with seed ``seed + repeat`` over the engines,
    so every engine validates exactly once per repeat and never shares a fold with itself.
    """
    groups = frame["unit_id"].to_numpy()
    engines = np.sort(np.unique(groups))
    if n_folds < 2 or n_folds > len(engines):
        raise ValueError(f"Expected 2 <= n_folds <= {len(engines)} engines, got {n_folds}")
    for repeat in range(n_repeats):
        splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + repeat)
        for fold, (fitting, validation) in enumerate(splitter.split(engines, groups=engines)):
            yield repeat, fold, engines[fitting], engines[validation]


def multi_cutoff_endpoints(
    validation: pd.DataFrame,
    cutoffs_per_engine: int,
    rul_range: tuple[int, int],
    seed: int,
    repeat: int = 0,
) -> pd.DataFrame:
    """Select seeded cutoff observations whose true RUL spans ``rul_range`` in each engine.

    The validation engine's own run-to-failure history defines the truth (``lifetime - cycle``).
    NASA test labels are never consulted. The admissible RUL interval is cut into
    ``cutoffs_per_engine`` disjoint, near-equal strata with one uniform draw each,
    which covers short and long RUL instead of clustering. Engines with fewer admissible cycles contribute all of them. The
    random stream depends on ``(seed, repeat, unit_id)`` only, so cutoffs do not change with
    fold composition.
    """
    low, high = rul_range
    if cutoffs_per_engine < 1 or not 0 <= low < high:
        raise ValueError("Expected cutoffs_per_engine >= 1 and an ordered RUL range")
    lifetime = validation.groupby("unit_id")["cycle"].max()
    chosen: list[pd.DataFrame] = []
    for unit, last in lifetime.items():
        first_cycle, last_cycle = max(1, last - high), last - low
        admissible = np.arange(first_cycle, last_cycle + 1)
        if admissible.size == 0:
            continue
        if admissible.size <= cutoffs_per_engine:
            cycles = admissible
        else:
            random = np.random.default_rng([seed, repeat, int(unit)])
            strata = np.array_split(admissible, cutoffs_per_engine)
            cycles = np.array([random.choice(stratum) for stratum in strata])
        chosen.append(pd.DataFrame({"unit_id": unit, "cycle": cycles, "rul": last - cycles}))
    if not chosen:
        raise ValueError(f"No validation engine has cycles with RUL in {rul_range}")
    selected = pd.concat(chosen, ignore_index=True)
    rows = validation.reset_index().merge(selected, on=["unit_id", "cycle"], validate="one_to_one")
    return (
        rows.set_index("index").rename_axis(validation.index.name).sort_values(["unit_id", "cycle"])
    )
