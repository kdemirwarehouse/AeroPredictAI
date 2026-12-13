"""Experiment of ADR 018: how much do sensor faults hurt RUL estimates, and are they noticed?

Models are the Day 2 fold models of repeat 0, reproduced with unchanged settings and cached on
disk (the CV run never stored them). Faults are injected into raw windows at evaluation time
only; nothing is refitted on faulty data. No official test file is read.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.anomaly.detectors import make_detector
from aeropredict.anomaly.health import FittedDetector, fit_ood_detector
from aeropredict.config import TrainingConfig
from aeropredict.deep.windows import FrozenScaler, WindowBuilder
from aeropredict.evaluation.conformal import make_calibration, predict_bounds
from aeropredict.evaluation.cross_validation import Fold, protocol_folds
from aeropredict.features.engineering import EngineFeatures
from aeropredict.models.baseline import make_regressor, predict_nonnegative
from aeropredict.robustness.checks import SensorRules
from aeropredict.robustness.faults import FAULT_STEPS, inject_windows
from aeropredict.robustness.tabular import faulty_feature_columns
from aeropredict.robustness.windows import (
    padding_mask,
    raw_windows,
    real_step_counts,
    scale_windows,
)

LOGGER = logging.getLogger(__name__)
MODEL_KEYS = {
    "gru": ("gru", "window", "piecewise"),
    "lstm": ("lstm", "window", "piecewise"),
    "mlp": ("mlp", "window", "piecewise"),
    "xgboost": ("xgboost", "temporal", "piecewise"),
}
DEEP_NAMES = ("gru", "lstm", "mlp")
TRAIN_ORDER = ("xgboost", "gru", "lstm", "mlp")  # most important first (compute rule)
DETECTORS = ("isolation_forest", "autoencoder")
MAX_RUL = 150
MIN_CYCLE = FAULT_STEPS  # an onset before cycle 1 is impossible, so such cutoffs are skipped
BIAS_THRESHOLD = 10.0
WARN_THRESHOLD = 0.5
INTERVAL_METHOD, INTERVAL_LEVEL = "m4_normalized", 0.9
RESAMPLES = 1000
BOOTSTRAP_SEED = 42
PERMUTATION_REPEATS = 5
REPRODUCTION_TOLERANCE = 0.05
BUDGET_MINUTES = 60.0
EVALUATION_MINUTES = 10.0  # reserved for the scenarios, importance, and detector fits


def deep_predict(regressor, windows: NDArray[np.float32], mask: NDArray[np.bool_]) -> NDArray:
    """Run a fitted ``DeepRegressor`` network on scaled windows; clipped at 0, in cycles."""
    import torch

    with torch.no_grad():
        scaled = regressor.network_(torch.from_numpy(windows), torch.from_numpy(mask)).numpy()
    return np.maximum(scaled.astype(np.float64) * regressor.config.rul_cap, 0.0)


@dataclass
class FoldContext:
    """One fold of repeat 0: fitted preprocessing, cutoffs, clean inputs, models, and monitors."""

    fold: Fold
    builder: WindowBuilder
    scaler: FrozenScaler
    sensors: list[str]
    raw: NDArray[np.float64]
    cycles: NDArray[np.int64]
    mask: NDArray[np.bool_]
    features: pd.DataFrame
    window: int
    models: dict = field(default_factory=dict)
    clean: dict[str, NDArray] = field(default_factory=dict)
    detectors: dict[str, FittedDetector] = field(default_factory=dict)
    rules: SensorRules | None = None

    @property
    def points(self) -> pd.DataFrame:
        """The fold's ADR 006 cutoffs with ``unit_id``, ``cycle``, and true ``rul``."""
        return self.fold.endpoints

    @property
    def valid(self) -> NDArray[np.bool_]:
        """Cutoffs scored here: true RUL up to 150 and room for a 15-cycle fault."""
        return ((self.points["rul"] <= MAX_RUL) & (self.points["cycle"] >= MIN_CYCLE)).to_numpy()

    def predict(
        self,
        name: str,
        raw: NDArray,
        mask: NDArray,
        table: pd.DataFrame | None = None,
    ) -> NDArray:
        """Predict RUL with one model from raw windows, their mask, and (XGBoost) features."""
        model = self.models[name]
        if name in DEEP_NAMES:
            return deep_predict(model, scale_windows(self.scaler, raw), mask)
        return predict_nonnegative(model["pipeline"], self.features if table is None else table)


def repeat_zero_context_folds(train: pd.DataFrame, config: TrainingConfig) -> list[Fold]:
    """The five folds of repeat 0 (each engine validates once)."""
    folds = []
    for fold in protocol_folds(train, config):
        if fold.repeat != 0:
            break
        folds.append(fold)
    return folds


def build_context(fold: Fold, config: TrainingConfig) -> FoldContext:
    """Fit sensor selection and scaling on the fold's fitting engines; window its cutoffs."""
    window = config.deep.window
    builder = WindowBuilder(config).fit(fold.fitting)
    sensors = list(builder.sensors_)
    scaler = WindowBuilder.from_state(builder.state()).scaler_
    raw, cycles = raw_windows(fold.validation, sensors, window, fold.endpoints.index)
    expected, mask = builder.transform(fold.validation, fold.endpoints.index)
    if not np.allclose(scale_windows(scaler, raw), expected, rtol=1e-5, atol=1e-5):
        raise RuntimeError("Raw-window scaling disagrees with WindowBuilder")
    if not np.array_equal(padding_mask(cycles, window), mask):
        raise RuntimeError("Padding mask disagrees with WindowBuilder")
    generator = EngineFeatures(config, "temporal").fit(fold.fitting)
    if list(generator.sensors_) != sensors:
        raise RuntimeError("Tabular and window sensor selections differ")
    features = generator.transform(fold.validation).loc[fold.endpoints.index]
    return FoldContext(fold, builder, scaler, sensors, raw, cycles, mask, features, window)


def fit_model(name: str, ctx: FoldContext, config: TrainingConfig) -> dict:
    """Refit one Day 2 fold model with its original seed and settings (not a new training)."""
    fold = ctx.fold
    started = time.perf_counter()
    if name == "xgboost":
        generator = EngineFeatures(config, "temporal").fit(fold.fitting)
        pipeline = make_regressor("xgboost", config).fit(
            generator.transform(fold.fitting), fold.fitting["rul_piecewise"]
        )
        return {"pipeline": pipeline, "seconds": time.perf_counter() - started}
    from aeropredict.deep.training import DeepRegressor  # needs the optional `dl` extra

    seed = config.seed + 1000 * fold.repeat + fold.fold
    regressor = DeepRegressor(name, config, seed).fit(fold.fitting)
    return {
        "regressor": regressor,
        "seconds": time.perf_counter() - started,
        "epochs": regressor.epochs_run_,
        "best_epoch": regressor.best_epoch_,
    }


def load_or_fit(name: str, ctx: FoldContext, config: TrainingConfig, cache: Path) -> dict:
    """Return the cached fold model, fitting and caching it first when it is missing.

    The cache is a local pickle written by this function; load it only from trusted runs.
    """
    path = cache / f"fold{ctx.fold.fold}_{name}.joblib"
    if path.is_file():
        entry = joblib.load(path)
        entry["cached"] = True
        return entry
    entry = fit_model(name, ctx, config)
    cache.mkdir(parents=True, exist_ok=True)
    joblib.dump(entry, path)
    entry["cached"] = False
    LOGGER.info(
        "Reproduced fold model",
        extra={"details": {"model": name, "fold": ctx.fold.fold, "seconds": entry["seconds"]}},
    )
    return entry


def attach_models(
    contexts: Sequence[FoldContext],
    config: TrainingConfig,
    cache: Path,
    models: Sequence[str],
    budget_minutes: float = BUDGET_MINUTES,
    progress: Callable[[str], None] = print,
) -> tuple[list[str], dict]:
    """Reproduce (or load) the fold models in the order of ``TRAIN_ORDER``.

    Compute rule of ADR 018: after the first GRU fold, if the whole task is projected beyond
    the budget, the GRU and XGBoost are finished first and the other models are skipped. Returns
    the models that ran and a report with timings, skipped models, and the reasons.
    """
    started = time.perf_counter()
    report: dict = {"seconds": {}, "skipped": {}, "projection_minutes": None}
    ran: list[str] = []
    wanted = [name for name in TRAIN_ORDER if name in models]
    for position, name in enumerate(wanted):
        fold_seconds = []
        for index, ctx in enumerate(contexts):
            entry = load_or_fit(name, ctx, config, cache)
            ctx.models[name] = entry["regressor"] if name in DEEP_NAMES else entry
            fold_seconds.append(float(entry["seconds"]))
            progress(
                f"{name} fold {ctx.fold.fold}: {entry['seconds']:.0f} s"
                f"{' (cached)' if entry['cached'] else ''}"
            )
            if name == "gru" and index == 0 and not entry["cached"]:
                remaining = (len(contexts) - 1) * fold_seconds[0]
                later = sum(
                    fold_seconds[0] * (0.3 if other == "lstm" else 0.02) * len(contexts)
                    for other in wanted[position + 1 :]
                )
                elapsed = (time.perf_counter() - started) / 60
                projected = elapsed + (remaining + later) / 60 + EVALUATION_MINUTES
                report["projection_minutes"] = projected
                if projected > budget_minutes:
                    for other in wanted[position + 1 :]:
                        report["skipped"][other] = (
                            f"projected {projected:.0f} min exceeds the {budget_minutes:.0f} min "
                            "budget after the first GRU fold (ADR 018 compute rule)"
                        )
                    wanted = wanted[: position + 1]
        report["seconds"][name] = fold_seconds
        ran.append(name)
        if name not in wanted:
            break
    for name in wanted:
        if name not in ran:
            ran.append(name)
    for ctx in contexts:
        for name in ran:
            ctx.clean[name] = ctx.predict(name, ctx.raw, ctx.mask)
    return ran, report


def reproduction_check(contexts: Sequence[FoldContext], oof: pd.DataFrame) -> list[dict]:
    """Compare reproduced clean predictions with the saved ``cv_predictions`` (repeat 0)."""
    rows = []
    for name in contexts[0].clean:
        model, mode, target = MODEL_KEYS[name]
        saved = oof[
            (oof["model"] == model)
            & (oof["feature_mode"] == mode)
            & (oof["target"] == target)
            & (oof["repeat"] == 0)
        ].set_index(["unit_id", "cutoff_cycle"])["predicted_rul"]
        for ctx in contexts:
            keys = pd.MultiIndex.from_frame(ctx.points[["unit_id", "cycle"]])
            difference = np.abs(ctx.clean[name] - saved.reindex(keys).to_numpy())
            rows.append(
                {
                    "model": name,
                    "fold": ctx.fold.fold,
                    "cutoffs": int(len(difference)),
                    "max_abs_diff": float(np.nanmax(difference)),
                    "mean_abs_diff": float(np.nanmean(difference)),
                    "missing": int(np.isnan(difference).sum()),
                }
            )
    return rows


def grouped_permutation_importance(
    contexts: Sequence[FoldContext], model: str = "gru", repeats: int = PERMUTATION_REPEATS
) -> pd.DataFrame:
    """RMSE increase after permuting one sensor's whole window across a fold's cutoffs.

    Clean data, cutoffs with true RUL up to 150, ``repeats`` shuffles per sensor and fold
    (seed 42), averaged over the folds. Sorted from the most to the least important sensor.
    """
    rows = []
    for ctx in contexts:
        keep = (ctx.points["rul"] <= MAX_RUL).to_numpy()
        raw, mask = ctx.raw[keep], ctx.mask[keep]
        truth = ctx.points["rul"].to_numpy()[keep]
        base = rmse(ctx.predict(model, raw, mask) - truth)
        for index, sensor in enumerate(ctx.sensors):
            for repeat in range(repeats):
                order = np.random.default_rng([42, ctx.fold.fold, index, repeat]).permutation(
                    len(raw)
                )
                shuffled = raw.copy()
                shuffled[:, :, index] = raw[order][:, :, index]
                increase = rmse(ctx.predict(model, shuffled, mask) - truth) - base
                rows.append({"sensor": sensor, "fold": ctx.fold.fold, "increase": increase})
    table = pd.DataFrame(rows).groupby(["sensor", "fold"], as_index=False)["increase"].mean()
    summary = table.groupby("sensor")["increase"].agg(["mean", "std"]).reset_index()
    return summary.rename(columns={"mean": "rmse_increase", "std": "fold_std"}).sort_values(
        "rmse_increase", ascending=False, ignore_index=True
    )


def rmse(error: NDArray) -> float:
    """Root mean squared error (NaN for no points)."""
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else float("nan")


def sensor_sets(sensors: Sequence[str], pairs: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    """Every sensor alone, then the requested pairs (kept in the given order)."""
    return [(sensor,) for sensor in sensors] + [tuple(pair) for pair in pairs]


def top_pairs(importance: pd.DataFrame, top: int = 3) -> list[tuple[str, str]]:
    """All pairs among the ``top`` most important sensors of a sorted importance table."""
    best = importance["sensor"].head(top).tolist()
    return [tuple(pair) for pair in combinations(best, 2)]


def fit_monitors(
    ctx: FoldContext, config: TrainingConfig, detectors: Sequence[str], threads: int
) -> None:
    """Fit the ADR 017 use-2 detectors and the rule-based checks on the fold's fitting engines."""
    windows = ctx.builder.transform(ctx.fold.fitting)[0]
    for name in detectors:
        ctx.detectors[name] = fit_ood_detector(make_detector(name, threads), windows)
    fitting_raw, fitting_cycles = raw_windows(ctx.fold.fitting, ctx.sensors, ctx.window)
    ctx.rules = SensorRules.fit(
        ctx.sensors,
        ctx.fold.fitting[ctx.sensors].to_numpy(dtype=float),
        fitting_raw,
        real_step_counts(fitting_cycles, ctx.window),
    )


@dataclass
class Observation:
    """Predictions and monitor flags of one fold for one scenario (valid cutoffs only)."""

    predictions: dict[str, NDArray]
    warnings: dict[str, NDArray]
    rules: dict[str, NDArray]


def observe(
    ctx: FoldContext,
    raw: NDArray,
    changed: list[int],
    clean_raw: NDArray,
    models: Sequence[str],
    config: TrainingConfig,
) -> Observation:
    """Predict with every model and run every monitor on (possibly faulty) raw windows.

    ``raw`` are the valid cutoffs' windows; ``changed`` lists the sensor columns that differ
    from ``clean_raw`` (used to update only the affected tabular features).
    """
    valid = ctx.valid
    cycles, mask = ctx.cycles[valid], ctx.mask[valid]
    scaled = scale_windows(ctx.scaler, raw)
    predictions: dict[str, NDArray] = {}
    for name in models:
        if name in DEEP_NAMES:
            predictions[name] = deep_predict(ctx.models[name], scaled, mask)
        else:
            table = ctx.features.loc[ctx.points.index[valid]].copy()
            if changed:
                names = [ctx.sensors[c] for c in changed]
                columns = faulty_feature_columns(
                    clean_raw[:, :, changed], raw[:, :, changed], cycles, names, table, config
                )
                table[columns.columns] = columns
            predictions[name] = predict_nonnegative(ctx.models[name]["pipeline"], table)
    warnings = {
        name: detector.reference.exceeds(detector.score(scaled))
        for name, detector in ctx.detectors.items()
    }
    rules = ctx.rules.flags(raw, real_step_counts(cycles, ctx.window))
    return Observation(predictions, warnings, rules)


@dataclass
class Pooled:
    """Cutoff-level results pooled over folds, in a fixed fold and cutoff order."""

    unit: NDArray
    rul: NDArray
    cycle: NDArray
    fold: NDArray
    prediction: dict[str, NDArray]
    lower: dict[str, NDArray]
    upper: dict[str, NDArray]
    warning: dict[str, NDArray]
    rules: dict[str, NDArray]


def _calibrations(
    contexts: Sequence[FoldContext], models: Sequence[str]
) -> dict[tuple[int, str], object]:
    """Per target fold and model: M4 calibration from the clean predictions of the other folds.

    Uses every cutoff of the other folds with true RUL up to 150 (ADR 016 rules, ADR 018).
    """
    result = {}
    for ctx in contexts:
        others = [other for other in contexts if other.fold.fold != ctx.fold.fold]
        truth = np.concatenate([o.points["rul"].to_numpy() for o in others])
        units = np.concatenate([o.points["unit_id"].to_numpy() for o in others])
        for name in models:
            prediction = np.concatenate([o.clean[name] for o in others])
            result[(ctx.fold.fold, name)] = make_calibration(prediction, truth, units)
    return result


def _pool(parts: list[dict]) -> Pooled:
    """Concatenate per-fold dictionaries produced by ``_fold_part``."""

    def cat(key: str) -> NDArray:
        return np.concatenate([p[key] for p in parts])

    def cat_map(key: str) -> dict[str, NDArray]:
        return {name: np.concatenate([p[key][name] for p in parts]) for name in parts[0][key]}

    return Pooled(
        cat("unit"),
        cat("rul"),
        cat("cycle"),
        cat("fold"),
        cat_map("prediction"),
        cat_map("lower"),
        cat_map("upper"),
        cat_map("warning"),
        cat_map("rules"),
    )


def _fold_part(
    ctx: FoldContext, observation: Observation, calibrations: dict, models: Sequence[str]
) -> dict:
    """One fold's valid cutoffs with predictions, M4 90% bounds, and monitor flags."""
    valid = ctx.valid
    points = ctx.points[valid]
    lower, upper = {}, {}
    for name in models:
        lower[name], upper[name] = predict_bounds(
            calibrations[(ctx.fold.fold, name)],
            INTERVAL_METHOD,
            INTERVAL_LEVEL,
            observation.predictions[name],
        )
    return {
        "unit": points["unit_id"].to_numpy(),
        "rul": points["rul"].to_numpy(dtype=float),
        "cycle": points["cycle"].to_numpy(),
        "fold": np.full(len(points), ctx.fold.fold),
        "prediction": observation.predictions,
        "lower": lower,
        "upper": upper,
        "warning": observation.warnings,
        "rules": observation.rules,
    }


def run_scenarios(
    contexts: Sequence[FoldContext],
    config: TrainingConfig,
    models: Sequence[str],
    sets: Sequence[tuple[str, ...]],
    sigma: NDArray,
    seed: int,
    faults: Sequence[str],
    progress: Callable[[str], None] = print,
) -> tuple[Pooled, dict[tuple[str, tuple[str, ...]], Pooled]]:
    """Evaluate the clean inputs and every fault × sensor-set scenario on all folds.

    ``sigma`` holds the standard deviation of each window sensor (the fault unit). Scenario
    ``i`` draws its noise from ``default_rng([seed, i, fold])``, so every model sees the same
    faulty windows. Returns the pooled clean result and a dictionary keyed by (fault, sensors).
    """
    calibrations = _calibrations(contexts, models)
    clean_parts: list[dict] = []
    for ctx in contexts:
        raw = ctx.raw[ctx.valid]
        clean_parts.append(
            _fold_part(ctx, observe(ctx, raw, [], raw, models, config), calibrations, models)
        )
    clean = _pool(clean_parts)
    scenarios: dict[tuple[str, tuple[str, ...]], list[dict]] = {}
    index = 0
    for fault in faults:
        for sensors in sets:
            columns = [contexts[0].sensors.index(s) for s in sensors]
            for ctx in contexts:
                valid = ctx.valid
                raw = ctx.raw[valid]
                rng = np.random.default_rng([seed, index, ctx.fold.fold])
                faulty = inject_windows(
                    raw,
                    columns,
                    fault,
                    sigma,
                    real_step_counts(ctx.cycles[valid], ctx.window),
                    rng if fault == "noise" else None,
                )
                observation = observe(ctx, faulty, columns, raw, models, config)
                scenarios.setdefault((fault, sensors), []).append(
                    _fold_part(ctx, observation, calibrations, models)
                )
            index += 1
        progress(f"fault {fault}: {len(sets)} sensor sets done")
    return clean, {key: _pool(parts) for key, parts in scenarios.items()}


def skipped_points(contexts: Sequence[FoldContext]) -> dict[str, int]:
    """Cutoff counts: all, with true RUL up to 150, and skipped for a too-early fault onset."""
    total = sum(len(ctx.points) for ctx in contexts)
    main = sum(int((ctx.points["rul"] <= MAX_RUL).sum()) for ctx in contexts)
    scored = sum(int(ctx.valid.sum()) for ctx in contexts)
    return {
        "cutoffs": total,
        "rul_up_to_150": main,
        "scored": scored,
        "skipped_cycle_below_15": main - scored,
    }


def example_trajectory(
    ctx: FoldContext, model: str, sensor: str, sigma: dict[str, float], lead: int = 80
) -> pd.DataFrame:
    """Clean and freeze-faulty predictions and warnings along one validation engine's life.

    The engine of the fold with the median lifetime gets a frozen ``sensor`` from ``lead``
    cycles before failure (at least from cycle 31) until the end. This is an illustration of
    one continuous fault; the scored scenarios use the 15-cycle fault of ADR 018.
    """
    from aeropredict.robustness.faults import inject_engine

    frame = ctx.fold.validation
    lifetimes = frame.groupby("unit_id")["cycle"].max()
    unit = int((lifetimes - lifetimes.median()).abs().sort_values(kind="stable").index[0])
    last = int(lifetimes[unit])
    onset = max(last - lead, 31)
    broken = inject_engine(frame, unit, onset, [sensor], "freeze", sigma)
    rows = frame.index[(frame["unit_id"] == unit) & (frame["cycle"] >= MIN_CYCLE)]
    table = {"unit_id": unit, "onset_cycle": onset, "sensor": sensor}
    result = {}
    for label, source in (("clean", frame), ("fault", broken)):
        raw, cycles = raw_windows(source, ctx.sensors, ctx.window, rows)
        mask = padding_mask(cycles, ctx.window)
        scaled = scale_windows(ctx.scaler, raw)
        result["cycle"] = cycles
        result[f"pred_{label}"] = (
            ctx.predict(model, raw, mask, None) if model in DEEP_NAMES else None
        )
        for name, detector in ctx.detectors.items():
            result[f"warn_{name}_{label}"] = detector.reference.exceeds(detector.score(scaled))
        result[f"warn_rules_{label}"] = ctx.rules.flags(raw, real_step_counts(cycles, ctx.window))[
            "any"
        ]
    out = pd.DataFrame({k: v for k, v in result.items() if v is not None})
    out["rul"] = last - out["cycle"]
    for key, value in table.items():
        out[key] = value
    return out
