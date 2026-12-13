"""Experiments of ADR 017: engine health score and out-of-distribution (OOD) warning.

Use 1 fits detectors on the healthy windows of fitting engines and scores validation engines.
Use 2 fits them on every fitting window and counts warnings on FD001 validation engines (S1),
FD003 training engines (S2, inferred clusters A and B), and raw FD002 training engines (S3).
No official test file is read, no RUL model is refitted, and no fitted quantity (sensor filter,
scaling, detector, threshold) ever sees a validation, FD003, or FD002 engine.
"""

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr

from aeropredict.anomaly.detectors import make_detector
from aeropredict.anomaly.health import (
    FALSE_ALARM_RUL,
    HEALTHY_CYCLES,
    FittedDetector,
    engine_trajectory_metrics,
    false_alarm_rate,
    fit_health_detector,
    fit_ood_detector,
    summarize_engines,
)
from aeropredict.config import TrainingConfig
from aeropredict.data.splitting import multi_cutoff_endpoints
from aeropredict.deep.windows import WindowBuilder
from aeropredict.evaluation.conformal import Calibration, interval_frame
from aeropredict.evaluation.cross_validation import protocol_folds

BANDS = (("0-30", -1, 30), ("30-80", 30, 80), ("80-150", 80, 150), ("150+", 150, np.inf))
RESAMPLES = 1000
BOOTSTRAP_SEED = 42
MAIN_MAX_RUL = 150
INTERVAL_LEVEL = 0.9
Interval = tuple[float, float]


def clean(value):
    """Make nested results JSON-safe: NaN and inf become None, NumPy scalars become Python."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def engine_ratio_interval(
    units: NDArray,
    numerator: NDArray,
    denominator: NDArray | None = None,
    transform=None,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Interval:
    """95% interval of ``sum(numerator) / sum(denominator)`` resampling whole engines.

    ``denominator`` defaults to one per point (a mean). ``transform`` (for example ``np.sqrt``)
    is applied to the ratio. Resamples with an empty denominator are dropped.
    """
    units = np.asarray(units)
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.ones_like(numerator) if denominator is None else np.asarray(denominator, float)
    _, inverse = np.unique(units, return_inverse=True)
    engines = inverse.max() + 1
    num = np.bincount(inverse, weights=numerator, minlength=engines)
    den = np.bincount(inverse, weights=denominator, minlength=engines)
    draws = np.random.default_rng(seed).multinomial(
        engines, np.full(engines, 1 / engines), resamples
    )
    top, bottom = draws @ num, draws @ den
    valid = bottom > 0
    if not valid.any():
        return float("nan"), float("nan")
    ratio = top[valid] / bottom[valid]
    ratio = transform(ratio) if transform is not None else ratio
    return float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))


def band_labels(rul: NDArray) -> NDArray:
    """Name the ADR RUL band (0-30, 30-80, 80-150, 150+) of each true RUL."""
    out = np.empty(len(rul), dtype=object)
    for name, low, high in BANDS:
        out[(np.asarray(rul) > low) & (np.asarray(rul) <= high)] = name
    return out


def rate_summary(units: NDArray, flags: NDArray, rul: NDArray) -> dict:
    """Warning rate with an engine-bootstrap interval, overall, up to 150, and by band."""
    flags = np.asarray(flags, dtype=float)
    rul = np.asarray(rul)
    units = np.asarray(units)

    def one(mask: NDArray) -> dict:
        if not mask.any():
            return {"points": 0, "rate": None, "ci": [None, None]}
        low, high = engine_ratio_interval(units[mask], flags[mask])
        return {"points": int(mask.sum()), "rate": float(flags[mask].mean()), "ci": [low, high]}

    result = {"all": one(np.ones(len(flags), dtype=bool)), "le150": one(rul <= MAIN_MAX_RUL)}
    labels = band_labels(rul)
    result["bands"] = {name: one(labels == name) for name, _, _ in BANDS}
    result["engines"] = int(len(np.unique(units)))
    return result


def _frame_windows(builder: WindowBuilder, frame: pd.DataFrame) -> NDArray[np.float32]:
    """Windows of every row of ``frame`` in row order, built from the fitted builder."""
    return builder.transform(frame)[0]


def _positions(frame: pd.DataFrame, keys: pd.DataFrame) -> NDArray[np.int64]:
    """Row positions in ``frame`` of the (unit_id, cycle) pairs in ``keys``; all must exist."""
    index = pd.MultiIndex.from_frame(frame[["unit_id", "cycle"]])
    wanted = pd.MultiIndex.from_frame(keys[["unit_id", "cycle"]])
    positions = index.get_indexer(wanted)
    if (positions < 0).any():
        raise ValueError("Some evaluation points are not observations of the frame")
    return positions


def repeat_zero_folds(train: pd.DataFrame, config: TrainingConfig):
    """The five folds of repeat 0 of the ADR 006 protocol (each engine validates once)."""
    for fold in protocol_folds(train, config):
        if fold.repeat != 0:
            break
        yield fold


def health_experiment(
    train: pd.DataFrame, config: TrainingConfig, detectors: Sequence[str], num_threads: int = 0
) -> tuple[dict, pd.DataFrame]:
    """Use 1: health score on FD001 validation engines, repeat 0 × 5 folds.

    Returns the report and a table of every validation cycle (scores, health, alarm).
    """
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in detectors}
    fits: dict[str, list[dict]] = {name: [] for name in detectors}
    for fold in repeat_zero_folds(train, config):
        builder = WindowBuilder(config).fit(fold.fitting)
        fit_windows = _frame_windows(builder, fold.fitting)
        validation_windows = _frame_windows(builder, fold.validation)
        cutoff = fold.validation.index.isin(fold.endpoints.index)
        for name in detectors:
            started = time.perf_counter()
            fitted = fit_health_detector(
                make_detector(name, num_threads), fit_windows, fold.fitting["cycle"].to_numpy()
            )
            seconds = time.perf_counter() - started
            raw = fitted.score(validation_windows)
            table = pd.DataFrame(
                {
                    "detector": name,
                    "fold": fold.fold,
                    "unit_id": fold.validation["unit_id"].to_numpy(),
                    "cycle": fold.validation["cycle"].to_numpy(),
                    "rul": fold.validation["rul_linear"].to_numpy(),
                    "raw_score": raw,
                    "health": fitted.reference.percentile(raw),
                    "alarm": fitted.reference.exceeds(raw),
                    "is_cutoff": cutoff,
                }
            )
            tables[name].append(table)
            fits[name].append(
                {
                    "fold": fold.fold,
                    "fit_seconds": seconds,
                    "healthy_windows": int((fold.fitting["cycle"] <= HEALTHY_CYCLES).sum()),
                    "threshold": fitted.reference.threshold,
                    "epochs_final_loss": getattr(fitted.detector, "losses_", [None])[-1],
                }
            )
    report: dict = {"detectors": {}, "protocol": "repeat 0 x 5 folds, ADR 006"}
    frames = []
    for name in detectors:
        table = pd.concat(tables[name], ignore_index=True)
        frames.append(table)
        report["detectors"][name] = {**_health_metrics(table), "folds": fits[name]}
    return report, pd.concat(frames, ignore_index=True)


def _health_metrics(table: pd.DataFrame) -> dict:
    """Spearman, monotonicity, lead time, and false alarms from one detector's table."""
    cutoffs = table[table["is_cutoff"]]

    def rho(frame: pd.DataFrame, capped: bool = False) -> float:
        target = frame["rul"].clip(upper=FALSE_ALARM_RUL) if capped else frame["rul"]
        return float(spearmanr(frame["health"], target).statistic)

    per_fold = [rho(group) for _, group in cutoffs.groupby("fold")]
    engines = pd.DataFrame(
        [
            {
                "unit_id": unit,
                **engine_trajectory_metrics(
                    g["cycle"].to_numpy(), g["rul"].to_numpy(), g["health"], g["alarm"]
                ),
            }
            for unit, g in table.groupby("unit_id")
        ]
    )
    healthy_phase = table[table["cycle"] <= HEALTHY_CYCLES]
    return {
        "cutoff_points": int(len(cutoffs)),
        "spearman_rul_pooled": rho(cutoffs),
        "spearman_rul_per_fold_mean": float(np.mean(per_fold)),
        "spearman_rul_per_fold_std": float(np.std(per_fold, ddof=1)),
        "spearman_capped_rul_pooled": rho(cutoffs, capped=True),
        "trajectory": summarize_engines(engines),
        "false_alarm_cutoffs": false_alarm_rate(cutoffs["rul"], cutoffs["alarm"]),
        "false_alarm_cutoffs_points": int((cutoffs["rul"] > FALSE_ALARM_RUL).sum()),
        "false_alarm_trajectory": false_alarm_rate(table["rul"], table["alarm"]),
        "alarm_rate_first_30_cycles": float(healthy_phase["alarm"].mean()),
        "alarm_rate_all_cycles": float(table["alarm"].mean()),
        "alarm_rate_last_30_cycles": float(table[table["rul"] < 30]["alarm"].mean()),
    }


def ood_s1(
    train: pd.DataFrame, config: TrainingConfig, detectors: Sequence[str], num_threads: int = 0
) -> tuple[dict, pd.DataFrame]:
    """S1: warning rate on FD001 validation engines at the protocol cutoffs (repeat 0)."""
    rows = []
    fits: dict[str, list[dict]] = {name: [] for name in detectors}
    for fold in repeat_zero_folds(train, config):
        builder = WindowBuilder(config).fit(fold.fitting)
        fit_windows = _frame_windows(builder, fold.fitting)
        points = fold.endpoints
        point_windows = builder.transform(fold.validation, rows=points.index)[0]
        for name in detectors:
            started = time.perf_counter()
            fitted = fit_ood_detector(make_detector(name, num_threads), fit_windows)
            seconds = time.perf_counter() - started
            raw = fitted.score(point_windows)
            rows.append(
                pd.DataFrame(
                    {
                        "scenario": "S1",
                        "detector": name,
                        "unit_id": points["unit_id"].to_numpy(),
                        "cycle": points["cycle"].to_numpy(),
                        "rul": points["rul"].to_numpy(),
                        "raw_score": raw,
                        "threshold": fitted.reference.threshold,
                        "warn": fitted.reference.exceeds(raw),
                    }
                )
            )
            fits[name].append({"fold": fold.fold, "fit_seconds": seconds})
    return fits, pd.concat(rows, ignore_index=True)


def fit_full_detectors(
    source: pd.DataFrame, config: TrainingConfig, detectors: Sequence[str], num_threads: int = 0
) -> tuple[WindowBuilder, dict[str, FittedDetector], dict[str, float]]:
    """Fit the scaling and the OOD detectors once on all source (FD001) training engines."""
    builder = WindowBuilder(config).fit(source)
    windows = _frame_windows(builder, source)
    fitted, seconds = {}, {}
    for name in detectors:
        started = time.perf_counter()
        fitted[name] = fit_ood_detector(make_detector(name, num_threads), windows)
        seconds[name] = time.perf_counter() - started
    return builder, fitted, seconds


def score_points(
    builder: WindowBuilder,
    fitted: dict[str, FittedDetector],
    frame: pd.DataFrame,
    points: pd.DataFrame,
    scenario: str,
) -> pd.DataFrame:
    """Raw scores and warnings of each detector at the (unit_id, cycle) points of ``frame``.

    Extra columns of ``points`` (for example ``repeat``) are carried to the output.
    """
    windows = _frame_windows(builder, frame)[_positions(frame, points)]
    parts = []
    for name, detector in fitted.items():
        raw = detector.score(windows)
        parts.append(
            points.assign(
                scenario=scenario,
                detector=name,
                raw_score=raw,
                threshold=detector.reference.threshold,
                warn=detector.reference.exceeds(raw),
            )
        )
    return pd.concat(parts, ignore_index=True)


def protocol_points(frame: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    """ADR 006 cutoffs for every training engine of a subset, all repeats (seed, repeat, unit)."""
    protocol = config.protocol
    parts = [
        multi_cutoff_endpoints(
            frame, protocol.cutoffs_per_engine, protocol.cutoff_rul_range, config.seed, repeat
        ).assign(repeat=repeat)
        for repeat in range(protocol.n_repeats)
    ]
    return pd.concat(parts, ignore_index=True)


def rmse(error: NDArray) -> float:
    """Root mean squared error (NaN for no points)."""
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else float("nan")


def group_report(frame: pd.DataFrame, mask: NDArray, total: int) -> dict:
    """RMSE (with an engine-bootstrap interval), bias, and M4 coverage of a group of points."""
    part = frame[mask]
    if part.empty:
        return {"points": 0, "share": 0.0}
    low, high = engine_ratio_interval(
        part["unit_id"].to_numpy(), part["error"].to_numpy() ** 2, transform=np.sqrt
    )
    return {
        "points": int(len(part)),
        "share": float(len(part) / total),
        "engines": int(part["unit_id"].nunique()),
        "rmse": rmse(part["error"].to_numpy()),
        "rmse_ci": [low, high],
        "bias": float(part["error"].mean()),
        "coverage_90": float(part["covered"].mean()),
        "below_lower_90": float(part["below"].mean()),
        "mean_width_90": float(part["width"].mean()),
    }


def prediction_frame(
    predictions: pd.DataFrame, calibration: Calibration, method: str
) -> pd.DataFrame:
    """Add error, M4 interval coverage at 90%, and the below-lower flag to GRU predictions."""
    bounds = interval_frame(calibration, method, INTERVAL_LEVEL, predictions["predicted_rul"])
    lower, upper = bounds["lower"].to_numpy(), bounds["upper"].to_numpy()
    truth = predictions["true_rul"].to_numpy()
    return predictions.assign(
        error=predictions["predicted_rul"].to_numpy() - truth,
        lower=lower,
        upper=upper,
        width=upper - lower,
        covered=(truth >= lower) & (truth <= upper),
        below=truth < lower,
    )


def selective_report(
    frame: pd.DataFrame, warn: NDArray, draws: int = RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    """Warned versus unwarned groups and selective prediction (only unwarned points kept)."""
    warn = np.asarray(warn, dtype=bool)
    total = len(frame)
    everything = group_report(frame, np.ones(total, dtype=bool), total)
    warned = group_report(frame, warn, total)
    kept = group_report(frame, ~warn, total)
    random = np.random.default_rng(seed)
    error = frame["error"].to_numpy()
    covered = frame["covered"].to_numpy()
    dropped = int(warn.sum())
    rmse_draws, cover_draws = [], []
    for _ in range(draws):
        keep = np.ones(total, dtype=bool)
        keep[random.choice(total, size=dropped, replace=False)] = False
        rmse_draws.append(rmse(error[keep]))
        cover_draws.append(covered[keep].mean())
    return {
        "all": everything,
        "warned": warned,
        "unwarned": kept,
        "selective": {
            "kept_share": float(1 - dropped / total),
            "given_up_share": float(dropped / total),
            "given_up_points": dropped,
            "rmse_kept": kept.get("rmse"),
            "bias_kept": kept.get("bias"),
            "coverage_90_kept": kept.get("coverage_90"),
            "random_drop_rmse_mean": float(np.mean(rmse_draws)),
            "random_drop_coverage_90_mean": float(np.mean(cover_draws)),
        },
    }


def main_question(
    scores: pd.DataFrame,
    predictions: pd.DataFrame,
    clusters: pd.DataFrame,
    calibration: Calibration,
    method: str,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Does the FD003 warning foresee a large GRU error? (true RUL <= 150, ADR 012 cutoffs)

    ``scores`` are S2 points with ``unit_id``, ``cycle``, ``detector``, ``raw_score``, ``warn``;
    ``predictions`` are the GRU transfer predictions with ``cutoff_cycle`` and ``repeat``.
    """
    frame = prediction_frame(
        predictions[predictions["true_rul"] <= MAIN_MAX_RUL].merge(
            clusters[["unit_id", "cluster"]], on="unit_id", validate="many_to_one"
        ),
        calibration,
        method,
    )
    result: dict = {"points": int(len(frame)), "method": method, "level": INTERVAL_LEVEL}
    points: dict[str, pd.DataFrame] = {}
    for name, group in scores.groupby("detector"):
        key = group.set_index(["repeat", "unit_id", "cycle"])
        index = pd.MultiIndex.from_frame(
            frame[["repeat", "unit_id", "cutoff_cycle"]].rename(columns={"cutoff_cycle": "cycle"})
        )
        joined = key.reindex(index)
        if joined["warn"].isna().any():
            raise ValueError("Some transfer predictions have no anomaly score")
        scored = frame.assign(
            raw_score=joined["raw_score"].to_numpy(), warn=joined["warn"].to_numpy()
        )
        warn = scored["warn"].to_numpy(dtype=bool)
        entry = selective_report(scored, warn)
        entry["spearman_score_vs_error"] = float(
            spearmanr(scored["raw_score"], scored["error"]).statistic
        )
        entry["spearman_score_vs_abs_error"] = float(
            spearmanr(scored["raw_score"], scored["error"].abs()).statistic
        )
        entry["by_cluster"] = {
            label: selective_report(part, part["warn"].to_numpy(dtype=bool))
            for label, part in scored.groupby("cluster")
        }
        result[name] = entry
        points[name] = scored
    return result, points


__all__ = ["main_question", "health_experiment", "ood_s1", "fit_full_detectors", "score_points"]
