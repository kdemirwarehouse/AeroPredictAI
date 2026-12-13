"""Cross-conformal prediction intervals from out-of-fold RUL predictions (ADR 011).

The signed residual is ``r = true - pred``. An interval is ``[max(0, pred + q_lo), pred + q_hi]``.
Calibration residuals come from other folds of the same repeat, so they never involve the
target engine. Models are never refitted here, and only NumPy and pandas are needed.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

METHODS = ("m1_symmetric", "m2_asymmetric", "m3_mondrian")  # simplest first
# ADR 016 candidates, simplest first; M1 is the reference and the others are new.
METHODS_V2 = ("m1_symmetric", "m3b_equal_mass", "m4_normalized", "m4a_normalized_asymmetric")
ALL_METHODS = (*METHODS, *METHODS_V2[1:])
N_BUCKETS_V2 = 4  # M3b buckets of equal calibration mass (fixed by ADR 016)
NORMALIZER_C = 10.0  # M4 and M4a scale ``max(pred, 0) + c`` (fixed by ADR 016)
V2_COVERAGE_TOLERANCE = 0.02
V2_DANGER_MARGIN = 0.01
V2_MIN_NARROWING = 0.10
V2_PRIMARY_BAND = "0-30"
LEVELS = (0.8, 0.9)
BUCKET_EDGES = (0.0, 40.0, 80.0, 125.0)  # Mondrian buckets of the predicted RUL; last is open
MAX_CALIBRATION_RUL = 150.0
COVERAGE_TOLERANCE = 0.02
WIDTH_TIE = 0.02
BANDS: dict[str, tuple[float, float]] = {
    "le150": (0.0, 150.0 + 1e-9),
    "0-80": (0.0, 80.0),
    "0-30": (0.0, 30.0),
    "30-80": (30.0, 80.0),
    "80-150": (80.0, 150.0 + 1e-9),
    "150+": (150.0 + 1e-9, math.inf),
    "all": (0.0, math.inf),
}
FORMAT_VERSION = 1


def engine_weights(units: NDArray) -> NDArray[np.float64]:
    """Weight each residual by ``1 / (its engine's residual count)``: equal weight per engine."""
    _, inverse, counts = np.unique(units, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def weighted_upper_quantile(values: NDArray, weights: NDArray, level: float) -> float:
    """Smallest value whose cumulative weight reaches ``level * (W + 1)``, else ``inf``.

    ``W`` is the total weight; the extra unit is the test point itself (finite-sample rule).
    """
    if len(values) == 0:
        return math.inf
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(np.asarray(weights, dtype=float)[order])
    target = level * (cumulative[-1] + 1.0)
    if target > cumulative[-1] + 1e-12:
        return math.inf
    return float(
        np.asarray(values, dtype=float)[order][np.searchsorted(cumulative, target - 1e-12)]
    )


def bucket_of(prediction: NDArray) -> NDArray[np.int64]:
    """Mondrian bucket index of each *predicted* RUL (never the true RUL)."""
    return np.searchsorted(np.asarray(BUCKET_EDGES[1:]), np.asarray(prediction), side="right")


def weighted_quantile_edges(values: NDArray, weights: NDArray, n_buckets: int) -> NDArray:
    """Interior edges that split the weighted ``values`` into ``n_buckets`` equal-mass buckets.

    Edge ``k`` is the smallest value whose cumulative weight reaches ``k / n_buckets`` of the
    total. Only the values (calibration predictions) are used, never a true RUL.
    """
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    if len(values) == 0:
        raise ValueError("Cannot place bucket edges without calibration predictions")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    targets = cumulative[-1] * np.arange(1, n_buckets) / n_buckets
    positions = np.minimum(np.searchsorted(cumulative, targets - 1e-12), len(values) - 1)
    return values[order][positions]


def normalizer(prediction: NDArray) -> NDArray[np.float64]:
    """Scale ``max(pred, 0) + c`` of the normalized scores (M4 and M4a)."""
    return np.maximum(np.asarray(prediction, dtype=float), 0.0) + NORMALIZER_C


@dataclass(frozen=True)
class Calibration:
    """Calibration residuals with the predictions that produced them and their weights."""

    prediction: NDArray[np.float64]
    residual: NDArray[np.float64]
    weight: NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.residual)


def make_calibration(
    prediction: NDArray, true: NDArray, units: NDArray, max_rul: float = MAX_CALIBRATION_RUL
) -> Calibration:
    """Keep cutoffs with true RUL <= ``max_rul`` and give every engine equal total weight."""
    prediction, true, units = (np.asarray(a) for a in (prediction, true, units))
    keep = true <= max_rul
    return Calibration(
        prediction[keep].astype(float),
        (true[keep] - prediction[keep]).astype(float),
        engine_weights(units[keep]),
    )


def _two_sided(residual: NDArray, weight: NDArray, level: float) -> tuple[float, float]:
    """Lower and upper residual quantiles, ``(1 - level) / 2`` of the mass on each side."""
    side = 1.0 - (1.0 - level) / 2.0
    return -weighted_upper_quantile(-residual, weight, side), weighted_upper_quantile(
        residual, weight, side
    )


def residual_quantiles(
    calibration: Calibration, method: str, level: float, prediction: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(q_lo, q_hi)`` per prediction; ``q_lo`` is added to ``pred`` (so usually < 0)."""
    prediction = np.asarray(prediction, dtype=float)
    resid, weight = calibration.residual, calibration.weight
    if method == "m1_symmetric":
        q = weighted_upper_quantile(np.abs(resid), weight, level)
        return np.full(len(prediction), -q), np.full(len(prediction), q)
    if method == "m4_normalized":
        q = weighted_upper_quantile(
            np.abs(resid) / normalizer(calibration.prediction), weight, level
        )
        scale = normalizer(prediction)
        return -q * scale, q * scale
    if method == "m4a_normalized_asymmetric":
        lo, hi = _two_sided(resid / normalizer(calibration.prediction), weight, level)
        scale = normalizer(prediction)
        return lo * scale, hi * scale
    pooled_lo, pooled_hi = _two_sided(resid, weight, level)
    if method == "m2_asymmetric":
        return np.full(len(prediction), pooled_lo), np.full(len(prediction), pooled_hi)
    if method == "m3b_equal_mass":
        edges = weighted_quantile_edges(calibration.prediction, weight, N_BUCKETS_V2)
        own = np.searchsorted(edges, calibration.prediction, side="right")
        target = np.searchsorted(edges, prediction, side="right")
        buckets = N_BUCKETS_V2
    elif method == "m3_mondrian":
        own, target = bucket_of(calibration.prediction), bucket_of(prediction)
        buckets = len(BUCKET_EDGES)
    else:
        raise ValueError(f"Unknown method {method!r}; expected one of {list(ALL_METHODS)}")
    q_lo, q_hi = np.empty(len(prediction)), np.empty(len(prediction))
    for bucket in range(buckets):
        inside = own == bucket
        lo, hi = _two_sided(resid[inside], weight[inside], level)
        q_lo[target == bucket] = pooled_lo if math.isinf(lo) else lo  # sparse bucket: pooled
        q_hi[target == bucket] = pooled_hi if math.isinf(hi) else hi
    return q_lo, q_hi


def predict_bounds(
    calibration: Calibration, method: str, level: float, prediction: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lower and upper bounds for ``prediction``; the lower bound is clipped at 0."""
    prediction = np.asarray(prediction, dtype=float)
    q_lo, q_hi = residual_quantiles(calibration, method, level, prediction)
    return np.maximum(prediction + q_lo, 0.0), prediction + q_hi


def _band_metrics(true: NDArray, lower: NDArray, upper: NDArray, band: str) -> dict[str, float]:
    low, high = BANDS[band]
    inside = (true >= low) & (true < high)
    if not inside.any():
        return {"n": 0, "coverage": np.nan, "width": np.nan, "danger": np.nan}
    t, lo, hi = true[inside], lower[inside], upper[inside]
    return {
        "n": int(inside.sum()),
        "coverage": float(((t >= lo) & (t <= hi)).mean()),
        "width": float((hi - lo).mean()),
        "danger": float((t < lo).mean()),
    }


def interval_metrics(true: NDArray, lower: NDArray, upper: NDArray) -> dict[str, dict[str, float]]:
    """Coverage, mean width, and dangerous-side rate per band of true RUL."""
    true, lower, upper = (np.asarray(a, dtype=float) for a in (true, lower, upper))
    return {band: _band_metrics(true, lower, upper, band) for band in BANDS}


def cross_conformal_fold_metrics(
    oof: pd.DataFrame,
    methods: tuple[str, ...] = METHODS,
    levels: tuple[float, ...] = LEVELS,
) -> pd.DataFrame:
    """Score every fold with calibration from the other folds of the same repeat.

    ``oof`` needs ``repeat, fold, unit_id, true_rul, predicted_rul`` for one candidate. Returns
    one row per (repeat, fold, method, level, band).
    """
    rows = []
    for repeat, block in oof.groupby("repeat"):
        for fold in sorted(block["fold"].unique()):
            target = block[block["fold"] == fold]
            pool = block[block["fold"] != fold]
            calibration = make_calibration(
                pool["predicted_rul"], pool["true_rul"], pool["unit_id"].to_numpy()
            )
            for method in methods:
                for level in levels:
                    lower, upper = predict_bounds(
                        calibration, method, level, target["predicted_rul"].to_numpy()
                    )
                    for band, values in interval_metrics(
                        target["true_rul"].to_numpy(), lower, upper
                    ).items():
                        rows.append(
                            {
                                "repeat": repeat,
                                "fold": fold,
                                "method": method,
                                "level": level,
                                "band": band,
                                **values,
                            }
                        )
    return pd.DataFrame(rows)


def summarize_folds(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over folds of each metric (empty bands are skipped)."""
    grouped = metrics.groupby(["method", "level", "band"], sort=False)
    table = grouped.agg(
        folds=("coverage", "count"),
        n=("n", "sum"),
        coverage=("coverage", "mean"),
        coverage_std=("coverage", "std"),
        width=("width", "mean"),
        width_std=("width", "std"),
        danger=("danger", "mean"),
        danger_std=("danger", "std"),
    )
    return table.reset_index()


def select_method(summary: pd.DataFrame, levels: tuple[float, ...] = LEVELS) -> dict:
    """Apply the ADR 011 selection rule to one model's ``summarize_folds`` table."""
    primary = max(levels)
    report = []
    for method in METHODS:
        deviation = {
            level: float(
                summary[
                    (summary["method"] == method)
                    & (summary["level"] == level)
                    & (summary["band"] == "le150")
                ]["coverage"].iloc[0]
                - level
            )
            for level in levels
        }
        width = float(
            summary[
                (summary["method"] == method)
                & (summary["level"] == primary)
                & (summary["band"] == "0-80")
            ]["width"].iloc[0]
        )
        report.append(
            {
                "method": method,
                "coverage_deviation": deviation,
                "eligible": all(abs(d) <= COVERAGE_TOLERANCE + 1e-12 for d in deviation.values()),
                "width_0_80_at_primary_level": width,
            }
        )
    eligible = [r for r in report if r["eligible"]]
    if eligible:
        narrowest = min(r["width_0_80_at_primary_level"] for r in eligible)
        tied = [
            r for r in eligible if r["width_0_80_at_primary_level"] <= narrowest * (1 + WIDTH_TIE)
        ]
        chosen = min(tied, key=lambda r: METHODS.index(r["method"]))
        reason = "narrowest 0-80 width among eligible methods; ties go to the simpler method"
    else:
        chosen = min(report, key=lambda r: max(abs(d) for d in r["coverage_deviation"].values()))
        reason = "no method within tolerance; smallest worst-case coverage deviation"
    return {
        "selected": chosen["method"],
        "reason": reason,
        "primary_level": primary,
        "tolerance": COVERAGE_TOLERANCE,
        "width_tie": WIDTH_TIE,
        "candidates": report,
    }


def select_method_v2(summary: pd.DataFrame, levels: tuple[float, ...] = LEVELS) -> dict:
    """Apply the ADR 016 selection rule to one model's ``summarize_folds`` table.

    A challenger must be valid (coverage within tolerance at both levels), safe (dangerous-side
    rate at the primary level at most ``V2_DANGER_MARGIN`` above M1's), and at least
    ``V2_MIN_NARROWING`` narrower than M1 in the 0-30 band at the primary level; otherwise M1
    stays. Among passing challengers the narrowest wins, widths within ``WIDTH_TIE`` tie, and the
    simpler method (earlier in ``METHODS_V2``) wins.
    """
    primary = max(levels)

    def cell(method: str, level: float, band: str, field: str) -> float:
        row = summary[
            (summary["method"] == method) & (summary["level"] == level) & (summary["band"] == band)
        ]
        return float(row[field].iloc[0])

    reference = METHODS_V2[0]
    base_danger = cell(reference, primary, "le150", "danger")
    base_width = cell(reference, primary, V2_PRIMARY_BAND, "width")
    report = []
    for method in METHODS_V2:
        deviation = {level: cell(method, level, "le150", "coverage") - level for level in levels}
        danger = cell(method, primary, "le150", "danger")
        width = cell(method, primary, V2_PRIMARY_BAND, "width")
        valid = all(abs(d) <= V2_COVERAGE_TOLERANCE + 1e-12 for d in deviation.values())
        safe = danger <= base_danger + V2_DANGER_MARGIN + 1e-12
        narrower = width <= base_width * (1.0 - V2_MIN_NARROWING) + 1e-12
        report.append(
            {
                "method": method,
                "coverage_deviation": deviation,
                "valid": valid,
                "danger_at_primary_level": danger,
                "safe": safe,
                "width_0_30_at_primary_level": width,
                "narrowing_vs_m1": 1.0 - width / base_width,
                "passes": method != reference and valid and safe and narrower,
            }
        )
    passing = [r for r in report if r["passes"]]
    if passing:
        narrowest = min(r["width_0_30_at_primary_level"] for r in passing)
        tied = [
            r for r in passing if r["width_0_30_at_primary_level"] <= narrowest * (1 + WIDTH_TIE)
        ]
        chosen = min(tied, key=lambda r: METHODS_V2.index(r["method"]))["method"]
        reason = (
            "narrowest 0-30 width at the primary level among challengers that are valid, safe, "
            "and at least 10% narrower than M1; ties go to the simpler method"
        )
    else:
        chosen = reference
        reason = "no challenger is valid, safe, and at least 10% narrower than M1; M1 stays"
    return {
        "selected": chosen,
        "reason": reason,
        "primary_level": primary,
        "primary_band": V2_PRIMARY_BAND,
        "coverage_tolerance": V2_COVERAGE_TOLERANCE,
        "danger_margin": V2_DANGER_MARGIN,
        "min_narrowing": V2_MIN_NARROWING,
        "width_tie": WIDTH_TIE,
        "normalizer_c": NORMALIZER_C,
        "buckets": N_BUCKETS_V2,
        "candidates": report,
    }


def save_calibration(
    path: Path, calibration: Calibration, method: str, extra: dict | None = None
) -> None:
    """Write the calibration residuals and the chosen method as JSON (read by predict_interval)."""
    payload = {
        "format_version": FORMAT_VERSION,
        "method": method,
        "levels": list(LEVELS),
        "bucket_edges": list(BUCKET_EDGES),
        "equal_mass_buckets": N_BUCKETS_V2,
        "normalizer_c": NORMALIZER_C,
        "max_calibration_rul": MAX_CALIBRATION_RUL,
        "calibration": {
            "prediction": calibration.prediction.tolist(),
            "residual": calibration.residual.tolist(),
            "weight": calibration.weight.tolist(),
        },
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_calibration(path: Path) -> tuple[Calibration, str]:
    """Read a file written by ``save_calibration`` and return the calibration and its method."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported conformal calibration format")
    c = payload["calibration"]
    calibration = Calibration(
        np.asarray(c["prediction"], float),
        np.asarray(c["residual"], float),
        np.asarray(c["weight"], float),
    )
    return calibration, payload["method"]


def interval_frame(
    calibration: Calibration, method: str, level: float, prediction: NDArray
) -> pd.DataFrame:
    """Return ``lower``, ``prediction``, ``upper`` columns for a prediction vector."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be strictly between 0 and 1")
    lower, upper = predict_bounds(calibration, method, level, prediction)
    return pd.DataFrame(
        {"lower": lower, "prediction": np.asarray(prediction, float), "upper": upper}
    )
