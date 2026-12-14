"""Evaluate whether sensor attributions agree with model perturbations."""

from collections.abc import Callable
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.explain.shap_values import SEED

DELETION_COUNTS = (1, 3, 5)
RANDOM_REPEATS = 20
BOOTSTRAP_RESAMPLES = 2000


def replace_sensors(
    inputs: NDArray[np.floating],
    means: NDArray[np.floating],
    groups: list[NDArray[np.intp]],
    selected: NDArray[np.integer],
) -> NDArray[np.floating]:
    """Replace selected groups per row across the relevant feature columns or all steps."""
    replace = np.zeros((len(inputs), inputs.shape[-1]), dtype=bool)
    for index, columns in enumerate(groups):
        rows = np.flatnonzero((selected == index).any(axis=1))
        replace[rows[:, None], columns] = True
    return np.where(
        replace.reshape((len(inputs),) + (1,) * (inputs.ndim - 2) + (-1,)), means, inputs
    )


def deletion_test(
    inputs: NDArray[np.floating],
    means: NDArray[np.floating],
    groups: list[NDArray[np.intp]],
    grouped_shap: NDArray[np.floating],
    prediction: NDArray[np.floating],
    predict: Callable[[NDArray[np.floating], NDArray[np.intp]], NDArray[np.floating]],
) -> pd.DataFrame:
    """Compare top-k mean replacements with 20 random k-subsets per point and k."""
    rng = np.random.default_rng(SEED)
    order = np.argsort(-np.abs(grouped_shap), axis=1, kind="stable")
    rows = np.arange(len(inputs))
    repeated = np.repeat(rows, RANDOM_REPEATS)
    results = []
    for k in DELETION_COUNTS:
        if k > len(groups):
            raise ValueError(f"Cannot delete {k} of {len(groups)} sensors")
        top = predict(replace_sensors(inputs, means, groups, order[:, :k]), rows)
        random = np.argsort(rng.random((len(repeated), len(groups))), axis=1)[:, :k]
        controls = predict(
            replace_sensors(inputs[repeated], means, groups, random), repeated
        ).reshape(len(rows), RANDOM_REPEATS)
        results.append(
            pd.DataFrame(
                {
                    "point": rows,
                    "k": k,
                    "shap_change": np.abs(top - prediction),
                    "random_change": np.abs(controls - prediction[:, None]).mean(axis=1),
                }
            )
        )
    return pd.concat(results, ignore_index=True)


def rank_agreement(left: pd.Series, right: pd.Series) -> float:
    """Spearman's rho over shared sensors, with average ranks for ties."""
    common = left.index.intersection(right.index)
    return float(left.loc[common].rank().corr(right.loc[common].rank()))


def fold_agreement(ranking: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Spearman correlations from a table of fold-by-sensor importances."""
    return pd.DataFrame.from_records(
        {
            "fold_a": left,
            "fold_b": right,
            "spearman": rank_agreement(ranking.loc[left].dropna(), ranking.loc[right].dropna()),
        }
        for left, right in combinations(ranking.index, 2)
    )


def deletion_summary(points: pd.DataFrame) -> pd.DataFrame:
    """Pool absolute changes and bootstrap their paired difference by whole engine."""
    records = []
    for (model, k), group in points.groupby(["model", "k"]):
        diff = group.assign(delta=group["shap_change"] - group["random_change"])
        engines = diff.groupby("unit_id")["delta"].agg(["sum", "size"])
        rng = np.random.default_rng(SEED)
        draws = rng.integers(len(engines), size=(BOOTSTRAP_RESAMPLES, len(engines)))
        sampled = engines["sum"].to_numpy()[draws].sum(axis=1)
        totals = engines["size"].to_numpy()[draws].sum(axis=1)
        lower, upper = np.quantile(sampled / totals, [0.025, 0.975])
        records.append(
            {
                "model": model,
                "k": k,
                "points": len(group),
                "shap_change": group["shap_change"].mean(),
                "random_change": group["random_change"].mean(),
                "delta": diff["delta"].mean(),
                "ci_low": lower,
                "ci_high": upper,
            }
        )
    return pd.DataFrame.from_records(records)
