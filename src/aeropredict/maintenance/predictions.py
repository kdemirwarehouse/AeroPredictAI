"""Per-cycle RUL estimates and warnings for every engine, produced once and cached (ADR 020).

S1 loads the repeat-0 fold models that ADR 018 cached (GRU and XGBoost) and never refits one: a
missing model is an error. S2 uses the ADR 012 transfer models (the ``day2_selected`` GRU bundle
and an XGBoost refit on all FD001 engines with the ADR 012 settings). The autoencoder warning of
ADR 017 is scored for every window of every engine. Only training files are read; torch is
imported here only through the cached models and the autoencoder.
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aeropredict.anomaly.detectors import make_detector
from aeropredict.anomaly.health import fit_ood_detector
from aeropredict.config import TrainingConfig
from aeropredict.deep.windows import WindowBuilder
from aeropredict.evaluation.anomaly import fit_full_detectors
from aeropredict.evaluation.cross_validation import protocol_folds
from aeropredict.evaluation.transfer import baseline_predictor
from aeropredict.features.engineering import EngineFeatures
from aeropredict.models.baseline import predict_nonnegative

AUTOENCODER = "autoencoder"
CACHE_NAME = "maintenance_cycle_predictions.csv"
META_NAME = "maintenance_cache_meta.json"
CHECK_TOLERANCE = 0.05  # cycles; the reproduction tolerance of ADR 018
GRU_KEY = ("gru", "window", "piecewise")
XGBOOST_KEY = ("xgboost", "temporal", "piecewise")


def _engine_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Engine, cycle, lifetime, and true RUL of every row of a labelled training frame."""
    lifetime = frame.groupby("unit_id")["cycle"].transform("max").to_numpy()
    true_rul = frame["rul_linear"].to_numpy()
    if (true_rul != lifetime - frame["cycle"].to_numpy()).any():
        raise ValueError("rul_linear is not lifetime - cycle")
    return pd.DataFrame(
        {
            "unit_id": frame["unit_id"].to_numpy(),
            "cycle": frame["cycle"].to_numpy(),
            "lifetime": lifetime,
            "true_rul": true_rul,
        },
        index=frame.index,
    )


def load_cached_fold_model(cache: Path, fold: int, name: str) -> dict:
    """Load one cached ADR 018 fold model; never fit. Load only from trusted local runs."""
    path = cache / f"fold{fold}_{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. The cached fold models come from "
            "`python scripts/evaluate_sensor_faults.py --stage importance` (ADR 018)."
        )
    return joblib.load(path)


def s1_cycle_table(
    train: pd.DataFrame, config: TrainingConfig, cache: Path, threads: int = 0
) -> tuple[pd.DataFrame, dict]:
    """S1: every cycle of the 100 validation engines of repeat 0 x 5 folds, both models.

    Columns: ``fold``, engine columns, ``is_cutoff`` (the ADR 006 protocol cutoffs, used for the
    conformal calibration), ``pred_gru``, ``pred_xgboost``, ``ae_score``, ``ae_threshold``,
    ``ae_warning`` (score strictly above the 99th percentile of the fold's fitting scores).
    """
    parts, folds_meta = [], []
    for fold in protocol_folds(train, config):
        if fold.repeat != 0:
            break
        started = time.perf_counter()
        validation = fold.validation
        gru = load_cached_fold_model(cache, fold.fold, "gru")["regressor"]
        xgboost = load_cached_fold_model(cache, fold.fold, "xgboost")["pipeline"]
        gru_estimate = gru.predict(validation)
        features = EngineFeatures(config, "temporal").fit(fold.fitting).transform(validation)
        xgboost_estimate = predict_nonnegative(xgboost, features)
        builder = WindowBuilder(config).fit(fold.fitting)
        detector = fit_ood_detector(
            make_detector(AUTOENCODER, threads), builder.transform(fold.fitting)[0]
        )
        raw = detector.score(builder.transform(validation)[0])
        table = _engine_columns(validation).assign(
            fold=fold.fold,
            is_cutoff=validation.index.isin(fold.endpoints.index),
            pred_gru=gru_estimate,
            pred_xgboost=xgboost_estimate,
            ae_score=raw,
            ae_threshold=detector.reference.threshold,
            ae_warning=detector.reference.exceeds(raw),
        )
        parts.append(table)
        folds_meta.append(
            {
                "fold": fold.fold,
                "engines": int(validation["unit_id"].nunique()),
                "rows": int(len(validation)),
                "autoencoder_threshold": detector.reference.threshold,
                "seconds": time.perf_counter() - started,
            }
        )
    table = pd.concat(parts, ignore_index=True)
    return table[_order(table)], {"folds": folds_meta}


def s2_cycle_table(
    source: pd.DataFrame,
    target: pd.DataFrame,
    config: TrainingConfig,
    bundle_path: Path,
    threads: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """S2: every cycle of the target (FD003) training engines with the FD001 transfer models.

    Sensor selection, scaling, the GRU bundle, the XGBoost refit, the autoencoder, and its
    threshold are all fitted on the source (FD001) engines only.
    """
    from aeropredict.deep.bundle import load_deep_bundle

    timings: dict[str, float] = {}
    tick = time.perf_counter()
    gru = load_deep_bundle(bundle_path).predict(target)
    timings["gru"] = time.perf_counter() - tick
    tick = time.perf_counter()
    xgboost = baseline_predictor("xgboost", source, config).predict(target)
    timings["xgboost"] = time.perf_counter() - tick
    tick = time.perf_counter()
    builder, fitted, fit_seconds = fit_full_detectors(source, config, [AUTOENCODER], threads)
    detector = fitted[AUTOENCODER]
    raw = detector.score(builder.transform(target)[0])
    timings["autoencoder"] = time.perf_counter() - tick
    table = _engine_columns(target).assign(
        fold=-1,
        is_cutoff=False,
        pred_gru=gru.reindex(target.index).to_numpy(),
        pred_xgboost=xgboost.reindex(target.index).to_numpy(),
        ae_score=raw,
        ae_threshold=detector.reference.threshold,
        ae_warning=detector.reference.exceeds(raw),
    )
    meta = {
        "seconds": timings,
        "autoencoder_fit_seconds": fit_seconds[AUTOENCODER],
        "autoencoder_threshold": detector.reference.threshold,
        "engines": int(target["unit_id"].nunique()),
        "rows": int(len(target)),
    }
    return table[_order(table)], meta


def _order(table: pd.DataFrame) -> list[str]:
    first = ["fold", "unit_id", "cycle", "lifetime", "true_rul", "is_cutoff"]
    return first + [c for c in table.columns if c not in first]


def max_difference(table: pd.DataFrame, reference: pd.DataFrame, column: str) -> dict:
    """Largest absolute gap between cached estimates and a reference at (unit, cutoff cycle).

    ``reference`` has ``unit_id``, ``cutoff_cycle``, and ``predicted_rul`` (``cv_predictions``
    or ``transfer_predictions`` rows of one model). Rows are matched on engine and cycle.
    """
    wanted = reference.drop_duplicates(["unit_id", "cutoff_cycle"])
    joined = wanted.merge(
        table[["unit_id", "cycle", column]],
        left_on=["unit_id", "cutoff_cycle"],
        right_on=["unit_id", "cycle"],
        how="left",
        validate="one_to_one",
    )
    if joined[column].isna().any():
        raise ValueError("Some reference cutoffs are not in the cycle table")
    gap = (joined[column] - joined["predicted_rul"]).abs()
    return {"points": int(len(joined)), "max_abs_difference": float(gap.max())}


def select_reference(predictions: pd.DataFrame, key: tuple[str, str, str]) -> pd.DataFrame:
    """Rows of one model variant of a ``cv_predictions`` or ``transfer_predictions`` table."""
    model, mode, target = key
    return predictions[
        (predictions["model"] == model)
        & (predictions["feature_mode"] == mode)
        & (predictions["target"] == target)
    ]


def check_s1(table: pd.DataFrame, cv_predictions: pd.DataFrame) -> dict:
    """Compare the cached S1 estimates with ``cv_predictions`` (repeat 0) at the cutoffs."""
    repeat_zero = cv_predictions[cv_predictions["repeat"] == 0]
    report = {}
    for name, key in (("gru", GRU_KEY), ("xgboost", XGBOOST_KEY)):
        result = max_difference(table, select_reference(repeat_zero, key), f"pred_{name}")
        result["within_tolerance"] = result["max_abs_difference"] <= CHECK_TOLERANCE
        report[name] = result
    return report


def check_s2(table: pd.DataFrame, transfer_predictions: pd.DataFrame) -> dict:
    """Compare the cached S2 estimates with ``transfer_predictions`` (ADR 012) at its cutoffs."""
    report = {}
    for name, key in (("gru", GRU_KEY), ("xgboost", XGBOOST_KEY)):
        result = max_difference(table, select_reference(transfer_predictions, key), f"pred_{name}")
        result["within_tolerance"] = result["max_abs_difference"] <= CHECK_TOLERANCE
        report[name] = result
    return report


def finite_check(table: pd.DataFrame) -> dict:
    """Basic integrity of a cycle table: no missing estimate and non-negative estimates."""
    estimates = table[["pred_gru", "pred_xgboost"]].to_numpy()
    return {
        "rows": int(len(table)),
        "engines": int(table["unit_id"].nunique()),
        "all_finite": bool(np.isfinite(estimates).all()),
        "all_non_negative": bool((estimates >= 0).all()),
        "warning_rate": float(table["ae_warning"].mean()),
    }
