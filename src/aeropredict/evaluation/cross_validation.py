"""Score every baseline candidate across repeated grouped folds with multi-cutoff validation."""

import dataclasses
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from aeropredict.anomaly.onset import caps_by_unit, onset_caps
from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import SUBSETS, load_observations, raw_paths
from aeropredict.data.preprocessing import add_engine_capped_rul, add_training_rul
from aeropredict.data.splitting import (
    multi_cutoff_endpoints,
    repeated_group_folds,
    split_engines,
    validation_endpoints,
)
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.metrics import regression_metrics
from aeropredict.features.engineering import EngineFeatures
from aeropredict.features.operating_conditions import SUFFIX, OperatingConditionNormalizer
from aeropredict.models.baseline import MODEL_NAMES, make_regressor, predict_nonnegative

LOGGER = logging.getLogger(__name__)
ZS_MODELS = tuple(
    f"zs_{name}" for name in ("hi_linear", "chronos2_uni", "chronos2_cov", "timesfm25", "moirai2")
)
ZS2_MODELS = tuple(name.replace("zs_", "zs2_", 1) for name in ZS_MODELS)
DEEP_MODELS = ("mlp", "lstm", "gru", "cnn", "cnn_v2", "transformer", "patchtst")
MODES = ("snapshot", "temporal")
TARGETS = ("linear", "piecewise")
CANDIDATE = ["model", "feature_mode", "target"]
OPERATING_CONDITIONS = ("raw", "normalized")
RUL_BANDS = (0, 25, 50, 100, 150, 201)
LABEL_CAPS = ("fixed", "onset")
ONSET_MODELS = ("xgboost", "mlp", "gru")  # ADR 019: families re-trained with engine caps
ONSET_COLUMN = "rul_onset"
ONSET_TARGET = "onset"
ONSET_SUFFIX = "_onset"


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


def normalize_fold(fold: Fold) -> Fold:
    """Return the fold with sensors z-scored within operating conditions (ADR 015).

    Condition centres and per-condition statistics come from the fitting engines only;
    validation rows are assigned to the nearest fitted centre. Row indices are unchanged.
    """
    normalizer = OperatingConditionNormalizer().fit(fold.fitting)
    return dataclasses.replace(
        fold,
        fitting=normalizer.transform(fold.fitting),
        validation=normalizer.transform(fold.validation),
    )


def onset_fold(fold: Fold, config: TrainingConfig) -> tuple[Fold, pd.DataFrame]:
    """Return the fold with engine-specific onset labels on its fitting engines (ADR 019).

    The onset detector sees ``fold.fitting`` only. Validation rows and the scored cutoffs are
    returned untouched, so evaluation keeps using the raw uncapped true RUL.
    """
    caps = onset_caps(fold.fitting, config)
    labelled = add_engine_capped_rul(fold.fitting, caps_by_unit(caps), ONSET_COLUMN)
    return dataclasses.replace(fold, fitting=labelled), caps


def _record(
    fold: Fold,
    key: dict[str, str],
    estimate: np.ndarray,
    extra: dict[str, float] | None = None,
    columns: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Format one candidate's cutoff predictions and its fold metrics.

    ``columns`` holds optional per-cutoff extras (the zero-shot interval, for example).
    """
    points = fold.endpoints
    predictions = pd.DataFrame(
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
    if columns is not None:
        predictions = pd.concat([predictions, columns.reset_index(drop=True)], axis=1)
    score = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        **key,
        "n_engines": points["unit_id"].nunique(),
        "n_cutoffs": len(points),
        **regression_metrics(points["rul"], estimate),
        **(extra or {}),
    }
    return predictions, score


def evaluate_fold(
    fold: Fold,
    config: TrainingConfig,
    models: Sequence[str] = MODEL_NAMES,
    mode_suffix: str = "",
    label_cap: str = "fixed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit sensor selection, imputation, scaling, and models on fitting engines only.

    ``models`` may mix baseline names and deep names (see ``DEEP_MODELS``). Returns
    long-format cutoff predictions and per-candidate metrics for the fold. ``mode_suffix`` is
    appended to the feature mode of tabular and deep rows (``+opnorm`` for ADR 015).
    ``label_cap="onset"`` (ADR 019) trains XGBoost (temporal), MLP, and GRU on the engine-specific
    ``rul_onset`` column that ``onset_fold`` adds to ``fold.fitting``; rows are named
    ``<model>_onset`` and target ``onset``. ``"fixed"`` is the unchanged pipeline.
    """
    if label_cap not in LABEL_CAPS:
        raise ValueError(f"label_cap must be one of {LABEL_CAPS}")
    if label_cap == "onset":
        return _evaluate_onset_fold(fold, config, models, mode_suffix)
    unknown = set(models) - set(MODEL_NAMES) - set(DEEP_MODELS) - set(ZS_MODELS) - set(ZS2_MODELS)
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}")
    points = fold.endpoints
    predictions, scores = [], []

    def add(
        key: dict[str, str],
        estimate: np.ndarray,
        extra: dict[str, float] | None = None,
        columns: pd.DataFrame | None = None,
    ) -> None:
        frame, score = _record(fold, key, estimate, extra, columns)
        predictions.append(frame)
        scores.append(score)

    baselines = [name for name in MODEL_NAMES if name in models]
    for mode in MODES if baselines else ():
        generator = EngineFeatures(config, mode).fit(fold.fitting)
        x_fit = generator.transform(fold.fitting)
        x_validation = generator.transform(fold.validation).loc[points.index]
        for target, name in product(TARGETS, baselines):
            model = make_regressor(name, config).fit(x_fit, fold.fitting[f"rul_{target}"])
            estimate = predict_nonnegative(model, x_validation)
            add({"model": name, "feature_mode": mode + mode_suffix, "target": target}, estimate)
    for name in (name for name in DEEP_MODELS if name in models):
        from aeropredict.deep.training import DeepRegressor  # needs the optional `dl` extra

        seed = config.seed + 1000 * fold.repeat + fold.fold
        network = DeepRegressor(name, config, seed).fit(fold.fitting)
        estimate = network.predict(fold.validation, points.index)
        training = {
            "fit_seconds": network.fit_seconds_,
            "epochs": network.epochs_run_,
            "best_epoch": network.best_epoch_,
            "parameters": network.n_parameters_,
        }
        add(
            {"model": name, "feature_mode": "window" + mode_suffix, "target": "piecewise"},
            estimate,
            training,
        )
    for name in (name for name in (*ZS_MODELS, *ZS2_MODELS) if name in models):
        # Foundation-model imports stay inside aeropredict.zeroshot (optional `fm` environment).
        from aeropredict.zeroshot.evaluation import version_settings, zero_shot_fold

        key = version_settings(name)[2]

        estimate, columns, timing = zero_shot_fold(
            name, fold.fitting, fold.validation, points, config
        )
        add({"model": name, **key}, estimate, timing, columns)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(scores)


def _evaluate_onset_fold(
    fold: Fold, config: TrainingConfig, models: Sequence[str], mode_suffix: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ADR 019 branch of ``evaluate_fold``: same features, folds, and seeds; only the label differs."""
    unsupported = set(models) - set(ONSET_MODELS)
    if unsupported:
        raise ValueError(f"label_cap='onset' supports {ONSET_MODELS}, not {sorted(unsupported)}")
    if ONSET_COLUMN not in fold.fitting:
        raise ValueError("Fold has no onset labels; build it with onset_fold")
    points = fold.endpoints
    predictions, scores = [], []

    def add(key: dict[str, str], estimate: np.ndarray, extra: dict[str, float] | None = None):
        frame, score = _record(fold, key, estimate, extra)
        predictions.append(frame)
        scores.append(score)

    if "xgboost" in models:
        generator = EngineFeatures(config, "temporal").fit(fold.fitting)
        x_fit = generator.transform(fold.fitting)
        x_validation = generator.transform(fold.validation).loc[points.index]
        model = make_regressor("xgboost", config).fit(x_fit, fold.fitting[ONSET_COLUMN])
        key = {
            "model": "xgboost_temporal" + ONSET_SUFFIX,
            "feature_mode": "temporal" + mode_suffix,
            "target": ONSET_TARGET,
        }
        add(key, predict_nonnegative(model, x_validation))
    for name in (name for name in ("mlp", "gru") if name in models):
        from aeropredict.deep.training import DeepRegressor  # needs the optional `dl` extra

        seed = config.seed + 1000 * fold.repeat + fold.fold
        network = DeepRegressor(name, config, seed, target_column=ONSET_COLUMN).fit(fold.fitting)
        training = {
            "fit_seconds": network.fit_seconds_,
            "epochs": network.epochs_run_,
            "best_epoch": network.best_epoch_,
            "parameters": network.n_parameters_,
        }
        key = {
            "model": name + ONSET_SUFFIX,
            "feature_mode": "window" + mode_suffix,
            "target": ONSET_TARGET,
        }
        add(key, network.predict(fold.validation, points.index), training)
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
    """Write Parquet when an engine is installed, otherwise CSV; return the written path.

    An existing CSV stays CSV, so environments with and without pyarrow share one file.
    """
    if stem.with_suffix(".csv").is_file():
        table.to_csv(stem.with_suffix(".csv"), index=False)
        return stem.with_suffix(".csv")
    try:
        path = stem.with_suffix(".parquet")
        table.to_parquet(path, index=False)
    except ImportError:
        path = stem.with_suffix(".csv")
        table.to_csv(path, index=False)
    return path


def merge_results(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Add ``new`` rows; replace existing rows only for the candidates that were just re-run.

    Rows are matched on model and feature mode when both tables have the column, so a
    normalized run (``+opnorm``) never replaces the raw rows of the same model (ADR 015).
    """
    if existing is None or existing.empty:
        return new
    if "feature_mode" in existing and "feature_mode" in new:
        pairs = pd.MultiIndex.from_frame(new[["model", "feature_mode"]]).unique()
        current = pd.MultiIndex.from_frame(existing[["model", "feature_mode"]])
        kept = existing.loc[~current.isin(pairs)]
    else:
        kept = existing.loc[~existing["model"].isin(new["model"].unique())]
    return pd.concat([kept, new], ignore_index=True)


def run_cv(
    data: DataConfig,
    config: TrainingConfig,
    models: Sequence[str] = MODEL_NAMES,
    operating_conditions: str = "raw",
    label_cap: str = "fixed",
) -> dict[str, pd.DataFrame]:
    """Evaluate the chosen models under the configured protocol using official training data.

    Results are merged into the saved tables: only rows of the models run here are replaced,
    so earlier baselines and other deep models stay. The official NASA test observations and
    terminal labels are never opened here. ``operating_conditions="normalized"`` z-scores
    sensors within inferred flight conditions inside every fold (ADR 015); ``"raw"`` is the
    unchanged pipeline. ``label_cap="onset"`` (ADR 019) re-labels each fold's fitting engines with
    engine-specific caps from the fold's own fitting engines and runs only XGBoost, MLP, and GRU.
    """
    if label_cap not in LABEL_CAPS:
        raise ValueError(f"label_cap must be one of {LABEL_CAPS}")
    onset = label_cap == "onset"
    if onset and (set(models) - set(ONSET_MODELS)):
        raise ValueError(f"label_cap='onset' supports {ONSET_MODELS} only")
    if onset and operating_conditions != "raw":
        raise ValueError("label_cap='onset' does not support operating-condition normalization")
    if operating_conditions not in OPERATING_CONDITIONS:
        raise ValueError(f"operating_conditions must be one of {OPERATING_CONDITIONS}")
    normalized = operating_conditions == "normalized"
    if normalized and set(models) & {*ZS_MODELS, *ZS2_MODELS}:
        raise ValueError("Zero-shot models do not support operating-condition normalization")
    train_path = raw_paths(data.raw_dir, data.subset)[0]
    raw = load_observations(train_path)
    validate_observations(raw, SUBSETS[data.subset][0])
    train = add_training_rul(raw, config.rul_cap)
    predictions, metrics, cap_tables = [], [], []
    for fold in protocol_folds(train, config):
        if normalized:
            fold = normalize_fold(fold)
        if onset:
            fold, caps = onset_fold(fold, config)
            cap_tables.append(caps.assign(repeat=fold.repeat, fold=fold.fold))
        fold_predictions, fold_metrics = evaluate_fold(
            fold, config, models, SUFFIX if normalized else "", label_cap
        )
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
                    "models": list(models),
                    "best_rmse": float(fold_metrics["rmse"].min()),
                }
            },
        )
    output = data.metrics_dir()
    output.mkdir(parents=True, exist_ok=True)
    suffix = "" if config.protocol.name == "repeated_group_cv" else f"_{config.protocol.name}"
    stem = output / f"cv_predictions{suffix}"
    saved = next(
        (p for p in (stem.with_suffix(".parquet"), stem.with_suffix(".csv")) if p.is_file()), None
    )
    previous = None
    if saved is not None:
        previous = pd.read_parquet(saved) if saved.suffix == ".parquet" else pd.read_csv(saved)
    previous_metrics = output / f"cv_metrics{suffix}.csv"
    predictions_table = merge_results(previous, pd.concat(predictions, ignore_index=True))
    metrics_table = merge_results(
        pd.read_csv(previous_metrics) if previous_metrics.is_file() else None,
        pd.concat(metrics, ignore_index=True),
    )
    results = {
        "predictions": predictions_table,
        "metrics": metrics_table,
        "summary": summarize(metrics_table),
        "bands": error_by_rul_band(predictions_table),
    }
    save_table(predictions_table, stem)
    if cap_tables:
        pd.concat(cap_tables, ignore_index=True).to_csv(
            output / f"onset_caps_cv{suffix}.csv", index=False
        )
    for name in ("metrics", "summary", "bands"):
        results[name].to_csv(output / f"cv_{name}{suffix}.csv", index=False)
    return results
