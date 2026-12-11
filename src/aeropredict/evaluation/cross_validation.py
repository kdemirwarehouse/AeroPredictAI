"""Score every baseline candidate across repeated grouped folds with multi-cutoff validation."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import SUBSETS, load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.data.splitting import (
    multi_cutoff_endpoints,
    repeated_group_folds,
    split_engines,
    validation_endpoints,
)
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.metrics import regression_metrics
from aeropredict.features.engineering import EngineFeatures
from aeropredict.models.baseline import MODEL_NAMES, make_regressor, predict_nonnegative

LOGGER = logging.getLogger(__name__)
MODES = ("snapshot", "temporal")
TARGETS = ("linear", "piecewise")
CANDIDATE = ["model", "feature_mode", "target"]
RUL_BANDS = (0, 25, 50, 100, 150, 201)


@dataclass(frozen=True)
class Fold:
    """One engine-disjoint fitting/validation partition and its scored cutoffs."""

    repeat: int
    fold: int
    fitting: pd.DataFrame
    validation: pd.DataFrame
    endpoints: pd.DataFrame


def protocol_folds(train: pd.DataFrame, config: TrainingConfig) -> Iterator[Fold]:
    """Yield folds for the configured protocol from labeled official training engines.

    ``repeated_group_cv`` runs repeated GroupKFold with several seeded cutoffs per engine.
    ``day1_holdout`` reproduces the Day 1 single split with one cutoff per engine.
    """
    protocol = config.protocol
    if protocol.name == "day1_holdout":
        fitting, validation = split_engines(train, config.validation_fraction, config.seed)
        points = validation_endpoints(validation, config.validation_cutoff_fractions, config.seed)
        yield Fold(0, 0, fitting, validation, points.rename(columns={"rul_linear": "rul"}))
        return
    for repeat, fold, fitting_ids, validation_ids in repeated_group_folds(
        train, protocol.n_folds, protocol.n_repeats, config.seed
    ):
        validation = train.loc[train["unit_id"].isin(validation_ids)]
        points = multi_cutoff_endpoints(
            validation,
            protocol.cutoffs_per_engine,
            protocol.cutoff_rul_range,
            config.seed,
            repeat,
        )
        yield Fold(repeat, fold, train.loc[train["unit_id"].isin(fitting_ids)], validation, points)


def evaluate_fold(fold: Fold, config: TrainingConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit sensor selection, imputation, scaling, and models on fitting engines only.

    Returns long-format cutoff predictions and per-candidate metrics for the fold.
    """
    points = fold.endpoints
    predictions, scores = [], []
    for mode in MODES:
        generator = EngineFeatures(config, mode).fit(fold.fitting)
        x_fit = generator.transform(fold.fitting)
        x_validation = generator.transform(fold.validation).loc[points.index]
        for target, name in product(TARGETS, MODEL_NAMES):
            model = make_regressor(name, config).fit(x_fit, fold.fitting[f"rul_{target}"])
            estimate = predict_nonnegative(model, x_validation)
            key = {"model": name, "feature_mode": mode, "target": target}
            predictions.append(
                pd.DataFrame(
                    {
                        "unit_id": points["unit_id"].to_numpy(),
                        "fold": fold.fold,
                        "repeat": fold.repeat,
                        "cutoff_cycle": points["cycle"].to_numpy(),
                        "true_rul": points["rul"].to_numpy(),
                        **key,
                        "predicted_rul": estimate,
                    }
                )
            )
            scores.append(
                {
                    "repeat": fold.repeat,
                    "fold": fold.fold,
                    **key,
                    "n_engines": points["unit_id"].nunique(),
                    "n_cutoffs": len(points),
                    **regression_metrics(points["rul"], estimate),
                }
            )
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(scores)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold metrics: mean, spread, and mean within-fold RMSE rank per candidate."""
    ranked = metrics.assign(rank=metrics.groupby(["repeat", "fold"])["rmse"].rank(method="average"))
    summary = ranked.groupby(CANDIDATE).agg(
        folds=("rmse", "size"),
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        r2=("r2", "mean"),
        phm_score=("phm_score", "mean"),
        mean_rmse_rank=("rank", "mean"),
    )
    return summary.reset_index().sort_values("rmse", ignore_index=True)


def error_by_rul_band(predictions: pd.DataFrame) -> pd.DataFrame:
    """Report pooled MAE, RMSE, and mean signed error within bands of true RUL."""
    band = pd.cut(predictions["true_rul"], RUL_BANDS, right=False).astype(str)
    error = predictions["predicted_rul"] - predictions["true_rul"]
    table = (
        predictions.assign(rul_band=band, error=error, squared=error**2, absolute=error.abs())
        .groupby([*CANDIDATE, "rul_band"], observed=True)
        .agg(
            n=("error", "size"),
            mae=("absolute", "mean"),
            mse=("squared", "mean"),
            bias=("error", "mean"),
        )
        .reset_index()
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    return table


def save_table(table: pd.DataFrame, stem: Path) -> Path:
    """Write Parquet when an engine is installed, otherwise CSV; return the written path."""
    try:
        path = stem.with_suffix(".parquet")
        table.to_parquet(path, index=False)
    except ImportError:
        path = stem.with_suffix(".csv")
        table.to_csv(path, index=False)
    return path


def run_cv(data: DataConfig, config: TrainingConfig) -> dict[str, pd.DataFrame]:
    """Evaluate all candidates under the configured protocol using official training data only.

    The official NASA test observations and terminal labels are never opened here.
    """
    train_path = raw_paths(data.raw_dir, data.subset)[0]
    raw = load_observations(train_path)
    validate_observations(raw, SUBSETS[data.subset][0])
    train = add_training_rul(raw, config.rul_cap)
    predictions, metrics = [], []
    for fold in protocol_folds(train, config):
        fold_predictions, fold_metrics = evaluate_fold(fold, config)
        predictions.append(fold_predictions)
        metrics.append(fold_metrics)
        LOGGER.info(
            "Finished fold",
            extra={
                "details": {
                    "protocol": config.protocol.name,
                    "repeat": fold.repeat,
                    "fold": fold.fold,
                    "cutoffs": len(fold.endpoints),
                    "best_rmse": float(fold_metrics["rmse"].min()),
                }
            },
        )
    predictions_table = pd.concat(predictions, ignore_index=True)
    metrics_table = pd.concat(metrics, ignore_index=True)
    results = {
        "predictions": predictions_table,
        "metrics": metrics_table,
        "summary": summarize(metrics_table),
        "bands": error_by_rul_band(predictions_table),
    }
    output = data.metrics_dir()
    output.mkdir(parents=True, exist_ok=True)
    suffix = "" if config.protocol.name == "repeated_group_cv" else f"_{config.protocol.name}"
    save_table(predictions_table, output / f"cv_predictions{suffix}")
    for name in ("metrics", "summary", "bands"):
        results[name].to_csv(output / f"cv_{name}{suffix}.csv", index=False)
    return results
