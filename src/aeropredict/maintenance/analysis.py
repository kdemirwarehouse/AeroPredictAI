"""Summaries of simulated outcomes with paired engine-level bootstrap intervals (ADR 020).

One set of engine resamples (2,000 draws, seed 42) is shared by every policy, model, and cost
ratio of a scenario, so differences between policies are paired. The thresholds are fixed
inside the bootstrap: the intervals cover engine sampling given the chosen thresholds, not the
uncertainty of the threshold selection itself.
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.maintenance.policies import POLICIES

RESAMPLES = 2000
BOOTSTRAP_SEED = 42
PAIRED = (("P2", "P1"), ("P3", "P2"), ("P4", "P3"), ("P4", "P1"))  # (a, b): a minus b
MODEL_POLICIES = ("P2", "P3", "P4")  # the policies that use a model estimate
# ("P4", "P1") was added after the S2 results as a descriptive comparison (ADR 020 results).


def bootstrap_draws(
    engines: int, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> NDArray[np.int64]:
    """Multinomial engine counts, shape (resamples, engines); every row sums to ``engines``."""
    return np.random.default_rng(seed).multinomial(
        engines, np.full(engines, 1 / engines), resamples
    )


def interval(values: NDArray) -> list[float]:
    """The 95% percentile interval of bootstrap values (NaN-aware)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def _ratio(draws: NDArray, top: NDArray, bottom: NDArray) -> NDArray[np.float64]:
    """Ratio of weighted sums for every resample; NaN where the denominator is zero."""
    num, den = draws @ top, draws @ bottom
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def policy_arrays(frame: pd.DataFrame) -> dict[str, dict[str, NDArray]]:
    """Per-policy engine arrays, in the engine order of the first policy (checked equal)."""
    arrays: dict[str, dict[str, NDArray]] = {}
    order: NDArray | None = None
    for policy, part in frame.groupby("policy"):
        part = part.sort_values("unit_id")
        units = part["unit_id"].to_numpy()
        if order is None:
            order = units
        elif not np.array_equal(order, units):
            raise ValueError("Policies were not simulated on the same engines")
        arrays[str(policy)] = {
            "cost": part["cost"].to_numpy(float),
            "cycles": part["cycles"].to_numpy(float),
            "failed": (~part["planned"].to_numpy(bool)).astype(float),
            "planned": part["planned"].to_numpy(bool).astype(float),
            "wasted": part["wasted"].to_numpy(float),
            "fallback": part["fallback"].to_numpy(bool).astype(float),
        }
    return arrays


def _point(a: dict[str, NDArray]) -> float:
    """Cost per cycle of one policy's engines (total cost over total cycles)."""
    return float(a["cost"].sum() / a["cycles"].sum())


def summarize_cell(
    arrays: dict[str, dict[str, NDArray]], draws: NDArray
) -> dict[str, dict[str, object]]:
    """Metrics of every policy for one scenario, model, and cost ratio."""
    engines = draws.shape[1]
    per_cycle = {p: _ratio(draws, a["cost"], a["cycles"]) for p, a in arrays.items()}
    do_nothing, oracle = _point(arrays["P0"]), _point(arrays["P5"])
    result: dict[str, dict[str, object]] = {}
    for policy in POLICIES:
        a = arrays[policy]
        point = _point(a)
        planned = a["planned"].sum()
        result[policy] = {
            "cost_per_cycle": point,
            "cost_ci": interval(per_cycle[policy]),
            "failures": int(a["failed"].sum()),
            "failure_rate": float(a["failed"].mean()),
            "failure_ci": interval(draws @ a["failed"] / engines),
            "wasted_mean_planned": float(a["wasted"].sum() / planned) if planned else None,
            "wasted_ci": interval(_ratio(draws, a["wasted"], a["planned"])),
            "wasted_mean_all": float(a["wasted"].mean()),
            "savings": (do_nothing - point) / (do_nothing - oracle),
            "savings_ci": interval(
                (per_cycle["P0"] - per_cycle[policy]) / (per_cycle["P0"] - per_cycle["P5"])
            ),
            "fallback_share": float(a["fallback"].mean()),
        }
    return result


def _difference(top: dict[str, NDArray], bottom: dict[str, NDArray], draws: NDArray) -> dict:
    """Cost-per-cycle difference ``top - bottom`` with its paired bootstrap interval."""
    draw = _ratio(draws, top["cost"], top["cycles"]) - _ratio(
        draws, bottom["cost"], bottom["cycles"]
    )
    return {"difference": _point(top) - _point(bottom), "ci": interval(draw)}


def paired_differences(
    arrays: dict[str, dict[str, NDArray]],
    draws: NDArray,
    other: dict[str, dict[str, NDArray]] | None = None,
    names: tuple[str, str] = ("model", "other"),
) -> dict[str, dict[str, object]]:
    """Paired cost-per-cycle differences between policies, and between two models.

    ``PAIRED`` gives ``a - b`` within a model (keys ``"P2-P1"``). If ``other`` (the second
    model's arrays) is given, ``other - arrays`` is added for the policies that use a model
    (P2 to P4; the others are identical for both models) under the key
    ``"P2:<other>-<model>"`` with ``names = (model, other)``.
    """
    result = {f"{a}-{b}": _difference(arrays[a], arrays[b], draws) for a, b in PAIRED}
    if other is not None:
        for policy in MODEL_POLICIES:
            result[f"{policy}:{names[1]}-{names[0]}"] = _difference(
                other[policy], arrays[policy], draws
            )
    return result


def summarize(outcomes: pd.DataFrame, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED):
    """Nested summary ``{scenario: {model: {ratio: {policies, paired}}}}`` of an outcome table."""
    result: dict[str, dict] = {}
    for scenario, block in outcomes.groupby("scenario"):
        engines = block["unit_id"].nunique()
        draws = bootstrap_draws(engines, resamples, seed)
        models = sorted(block["model"].unique())
        entry: dict[str, dict] = {"engines": int(engines), "models": {}}
        cells = {
            (m, float(r)): policy_arrays(frame)
            for (m, r), frame in block.groupby(["model", "ratio"])
        }
        for model in models:
            entry["models"][model] = {}
            for ratio in sorted(block["ratio"].unique()):
                arrays = cells[(model, float(ratio))]
                second = models[1] if len(models) > 1 and model == models[0] else None
                paired = paired_differences(
                    arrays,
                    draws,
                    cells[(second, float(ratio))] if second else None,
                    (model, second or ""),
                )
                entry["models"][model][f"{ratio:g}"] = {
                    "policies": summarize_cell(arrays, draws),
                    "paired": paired,
                }
        result[str(scenario)] = entry
    return result
