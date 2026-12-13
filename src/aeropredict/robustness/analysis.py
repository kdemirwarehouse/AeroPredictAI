"""Turn pooled fault scenarios into the ADR 018 tables: sensitivity, detection, silent faults."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.config import TrainingConfig
from aeropredict.robustness.checks import CHECKS
from aeropredict.robustness.experiment import (
    BIAS_THRESHOLD,
    BOOTSTRAP_SEED,
    DETECTORS,
    MODEL_KEYS,
    RESAMPLES,
    WARN_THRESHOLD,
    FoldContext,
    Pooled,
)
from aeropredict.robustness.faults import (
    DRIFT_SIGMAS_PER_STEP,
    FAULT_CODES,
    FAULT_LABELS,
    FAULT_STEPS,
    SCALE_FACTOR,
)

SetKey = tuple[str, tuple[str, ...]]


def error_metrics(truth: NDArray, prediction: NDArray, lower: NDArray, upper: NDArray) -> dict:
    """RMSE, bias (positive = late), and M4 90% coverage, dangerous side, and width."""
    error = prediction - truth
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "coverage": float(((truth >= lower) & (truth <= upper)).mean()),
        "danger": float((truth < lower).mean()),
        "width": float((upper - lower).mean()),
    }


def union_warning(pooled: Pooled, detectors: Sequence[str] = DETECTORS) -> NDArray[np.bool_]:
    """The system warns when any of ``detectors`` warns."""
    return np.logical_or.reduce([pooled.warning[name] for name in detectors])


class Bootstrap:
    """Paired engine-level resampling shared by every scenario (same engines, same draws)."""

    def __init__(self, units: NDArray, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED):
        self.engines, self.inverse = np.unique(units, return_inverse=True)
        count = len(self.engines)
        self.draws = np.random.default_rng(seed).multinomial(
            count, np.full(count, 1.0 / count), resamples
        )
        self.count = np.bincount(self.inverse, minlength=count).astype(float)

    def _sums(self, values: NDArray) -> NDArray:
        return self.draws @ np.bincount(self.inverse, weights=values, minlength=len(self.engines))

    def rmse_increase(self, clean_error: NDArray, faulty_error: NDArray) -> tuple[float, float]:
        """95% interval of the RMSE increase (faulty minus clean)."""
        n = self.draws @ self.count
        diff = np.sqrt(self._sums(faulty_error**2) / n) - np.sqrt(self._sums(clean_error**2) / n)
        return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))

    def bias_shift(self, clean_error: NDArray, faulty_error: NDArray) -> tuple[float, float]:
        """95% interval of the bias shift (faulty minus clean mean error)."""
        n = self.draws @ self.count
        diff = self._sums(faulty_error - clean_error) / n
        return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def sensor_label(sensors: tuple[str, ...]) -> str:
    """Name of a sensor set: ``sensor_2`` or ``sensor_2+sensor_4``."""
    return "+".join(sensors)


def scenario_rows(
    clean: Pooled, scenarios: dict[SetKey, Pooled], models: Sequence[str]
) -> pd.DataFrame:
    """One row per model × fault × sensor set with every ADR 018 measure."""
    boot = Bootstrap(clean.unit)
    clean_union = union_warning(clean)
    rows = []
    for (fault, sensors), pooled in scenarios.items():
        if not np.array_equal(pooled.unit, clean.unit) or not np.array_equal(
            pooled.cycle, clean.cycle
        ):
            raise RuntimeError("Scenario points are not aligned with the clean points")
        union = union_warning(pooled)
        warn = {
            "warn_if": float(pooled.warning["isolation_forest"].mean()),
            "warn_ae": float(pooled.warning["autoencoder"].mean()),
            "warn_any": float(union.mean()),
            "warn_rules": float(pooled.rules["any"].mean()),
            "warn_any_rules": float((union | pooled.rules["any"]).mean()),
            **{f"warn_rule_{name}": float(pooled.rules[name].mean()) for name in CHECKS},
        }
        for model in models:
            c = error_metrics(
                clean.rul, clean.prediction[model], clean.lower[model], clean.upper[model]
            )
            f = error_metrics(
                pooled.rul, pooled.prediction[model], pooled.lower[model], pooled.upper[model]
            )
            clean_error = clean.prediction[model] - clean.rul
            faulty_error = pooled.prediction[model] - pooled.rul
            rmse_lo, rmse_hi = boot.rmse_increase(clean_error, faulty_error)
            bias_lo, bias_hi = boot.bias_shift(clean_error, faulty_error)
            shift = f["bias"] - c["bias"]
            rows.append(
                {
                    "model": model,
                    "fault": fault,
                    "fault_code": FAULT_CODES[fault],
                    "kind": "single" if len(sensors) == 1 else "pair",
                    "sensors": sensor_label(sensors),
                    "n_points": int(len(pooled.rul)),
                    "n_engines": int(len(np.unique(pooled.unit))),
                    "rmse_clean": c["rmse"],
                    "rmse_fault": f["rmse"],
                    "rmse_increase": f["rmse"] - c["rmse"],
                    "rmse_increase_lo": rmse_lo,
                    "rmse_increase_hi": rmse_hi,
                    "bias_clean": c["bias"],
                    "bias_fault": f["bias"],
                    "bias_shift": shift,
                    "bias_shift_lo": bias_lo,
                    "bias_shift_hi": bias_hi,
                    "coverage90_clean": c["coverage"],
                    "coverage90_fault": f["coverage"],
                    "danger90_clean": c["danger"],
                    "danger90_fault": f["danger"],
                    "width90_clean": c["width"],
                    "width90_fault": f["width"],
                    **warn,
                    "silent_dangerous": bool(
                        shift >= BIAS_THRESHOLD and warn["warn_any"] < WARN_THRESHOLD
                    ),
                    "silent_dangerous_if": bool(
                        shift >= BIAS_THRESHOLD and warn["warn_if"] < WARN_THRESHOLD
                    ),
                    "silent_dangerous_ae": bool(
                        shift >= BIAS_THRESHOLD and warn["warn_ae"] < WARN_THRESHOLD
                    ),
                    "silent_after_rules": bool(
                        shift >= BIAS_THRESHOLD and warn["warn_any_rules"] < WARN_THRESHOLD
                    ),
                }
            )
    del clean_union
    return pd.DataFrame(rows)


def clean_table(clean: Pooled, models: Sequence[str], contexts: Sequence[FoldContext]) -> dict:
    """Clean accuracy, interval quality, and false-alarm rates of every monitor."""
    union = union_warning(clean)
    result = {
        "models": {
            model: error_metrics(
                clean.rul, clean.prediction[model], clean.lower[model], clean.upper[model]
            )
            for model in models
        },
        "false_alarm": {
            "isolation_forest": float(clean.warning["isolation_forest"].mean()),
            "autoencoder": float(clean.warning["autoencoder"].mean()),
            "union": float(union.mean()),
            "rules_any": float(clean.rules["any"].mean()),
            "union_or_rules": float((union | clean.rules["any"]).mean()),
            **{f"rule_{name}": float(clean.rules[name].mean()) for name in CHECKS},
        },
        "points": int(len(clean.rul)),
        "engines": int(len(np.unique(clean.unit))),
    }
    sensors = contexts[0].sensors
    enabled = np.array([ctx.rules.repeat_enabled for ctx in contexts])
    rate = np.array([ctx.rules.repeat_rate for ctx in contexts])
    result["repeat_check"] = {
        sensor: {
            "enabled_folds": int(enabled[:, i].sum()),
            "fitting_tail_run_rate_mean": float(rate[:, i].mean()),
        }
        for i, sensor in enumerate(sensors)
    }
    return result


def detection_overview(rows: pd.DataFrame, scenarios: dict[SetKey, Pooled]) -> dict:
    """Detection rates per fault type, for single sensors and pairs, and rules versus detectors."""
    overview: dict = {}
    columns = [
        "warn_if",
        "warn_ae",
        "warn_any",
        "warn_rules",
        "warn_any_rules",
        *[f"warn_rule_{name}" for name in CHECKS],
    ]
    one_model = rows[rows["model"] == rows["model"].iloc[0]]
    for fault in one_model["fault"].unique():
        part = one_model[one_model["fault"] == fault]
        entry: dict = {}
        for kind in ("single", "pair"):
            cells = part[part["kind"] == kind]
            entry[kind] = {
                **{c: float(cells[c].mean()) for c in columns},
                "min_warn_any": float(cells["warn_any"].min()),
                "cells": int(len(cells)),
                "cells_below_50_any": int((cells["warn_any"] < WARN_THRESHOLD).sum()),
            }
        pooled = [p for (f, s), p in scenarios.items() if f == fault and len(s) == 1]
        detector = np.concatenate([union_warning(p) for p in pooled])
        rules = np.concatenate([p.rules["any"] for p in pooled])
        entry["rules_vs_detectors"] = {
            "both": float((detector & rules).mean()),
            "detectors_only": float((detector & ~rules).mean()),
            "rules_only": float((~detector & rules).mean()),
            "neither": float((~detector & ~rules).mean()),
        }
        overview[fault] = entry
    return overview


def sensitivity_overview(rows: pd.DataFrame, models: Sequence[str]) -> dict:
    """Mean and worst RMSE increase and bias shift per model and fault (single sensors)."""
    result: dict = {}
    singles = rows[rows["kind"] == "single"]
    for model in models:
        part = singles[singles["model"] == model]
        result[model] = {}
        for fault, cells in part.groupby("fault"):
            worst = cells.loc[cells["rmse_increase"].idxmax()]
            late = cells.loc[cells["bias_shift"].idxmax()]
            result[model][fault] = {
                "rmse_increase_mean": float(cells["rmse_increase"].mean()),
                "rmse_increase_max": float(worst["rmse_increase"]),
                "rmse_increase_max_sensor": worst["sensors"],
                "bias_shift_mean": float(cells["bias_shift"].mean()),
                "bias_shift_max": float(late["bias_shift"]),
                "bias_shift_max_sensor": late["sensors"],
                "cells_late_10": int((cells["bias_shift"] >= BIAS_THRESHOLD).sum()),
            }
    return result


def silent_lists(rows: pd.DataFrame) -> dict:
    """Silent dangerous triplets (bias shift >= 10, warning rate < 50%) for each monitor choice."""
    keep = [
        "model",
        "fault",
        "sensors",
        "kind",
        "rmse_increase",
        "bias_shift",
        "bias_shift_lo",
        "bias_shift_hi",
        "warn_if",
        "warn_ae",
        "warn_any",
        "warn_rules",
        "warn_any_rules",
        "danger90_fault",
        "coverage90_fault",
    ]
    result: dict = {}
    for name in (
        "silent_dangerous",
        "silent_dangerous_if",
        "silent_dangerous_ae",
        "silent_after_rules",
    ):
        cells = rows[rows[name]].sort_values("bias_shift", ascending=False)
        result[name] = {
            "count": int(len(cells)),
            "late_cells": int((rows["bias_shift"] >= BIAS_THRESHOLD).sum()),
            "by_model": cells.groupby("model").size().to_dict(),
            "by_fault": cells.groupby("fault").size().to_dict(),
            "items": cells[keep].to_dict("records"),
        }
    return result


def fault_sizes(train: pd.DataFrame, sensors: list[str], sigma: NDArray) -> dict:
    """Size of each fault in units of the sensor's standard deviation, per sensor."""
    mean = train[sensors].to_numpy(dtype=float).mean(axis=0)
    return {
        sensor: {
            "sigma": float(s),
            "mean": float(m),
            "scale_error_in_sigma": float(abs(SCALE_FACTOR - 1.0) * abs(m) / s),
            "zero_in_sigma": float(abs(m) / s),
            "drift_last_step_in_sigma": float(DRIFT_SIGMAS_PER_STEP * (FAULT_STEPS - 1)),
        }
        for sensor, m, s in zip(sensors, mean, sigma, strict=True)
    }


def summarize(
    clean: Pooled,
    scenarios: dict[SetKey, Pooled],
    contexts: Sequence[FoldContext],
    models: Sequence[str],
    sigma: NDArray,
    pairs: Sequence[tuple[str, ...]],
    extra: dict,
    train: pd.DataFrame,
    config: TrainingConfig,
) -> tuple[pd.DataFrame, dict]:
    """Build the per-scenario table and the JSON summary of the whole experiment."""
    rows = scenario_rows(clean, scenarios, models)
    sensors = contexts[0].sensors
    worst = {
        model: max(r["max_abs_diff"] for r in extra["reproduction"] if r["model"] == model)
        for model in models
    }
    summary = {
        "adr": "ADR 018",
        "models": list(models),
        "model_keys": {m: list(MODEL_KEYS[m]) for m in models},
        "faults": {
            f: FAULT_LABELS[f]
            for f in sorted({r for r in rows["fault"]}, key=list(FAULT_LABELS).index)
        },
        "sensors": sensors,
        "pairs": [list(p) for p in pairs],
        "seed": config.seed,
        "fault_steps": FAULT_STEPS,
        "thresholds": {"bias_shift_cycles": BIAS_THRESHOLD, "warn_rate": WARN_THRESHOLD},
        "reproduction_max_abs_diff": worst,
        "reproduction_exact": {m: bool(v <= 0.05) for m, v in worst.items()},
        **{k: extra[k] for k in ("importance", "training", "points", "skipped_models")},
        "fault_sizes": fault_sizes(train, sensors, sigma),
        "clean": clean_table(clean, models, contexts),
        "sensitivity": sensitivity_overview(rows, models),
        "detection": detection_overview(rows, scenarios),
        "silent": silent_lists(rows),
    }
    return rows, summary
