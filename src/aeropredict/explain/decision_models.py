"""Load frozen predictors and reuse aligned ADR 021 attribution batches."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.config import TrainingConfig
from aeropredict.data.ingestion import SENSORS
from aeropredict.deep.windows import WindowBuilder
from aeropredict.explain.cache import cached_values, digest_file, read_matching_values
from aeropredict.explain.experiment import TRANSFER_XGBOOST
from aeropredict.explain.shap_values import (
    ShapValues,
    WindowExplainer,
    explain_tree,
    feature_groups,
    fitting_background,
    group_tree_values,
    group_window_values,
)
from aeropredict.features.engineering import EngineFeatures
from aeropredict.maintenance.predictions import load_cached_fold_model
from aeropredict.robustness.faults import inject_windows
from aeropredict.robustness.windows import raw_windows, scale_windows

PointKey = tuple[int, int]
POINT_KEY = ["unit_id", "cycle"]
Inputs = tuple[NDArray, NDArray]


@dataclass
class FrozenModel:
    """The existing feature, prediction and attribution paths of one saved model."""

    path: Path
    sensors: list[str]
    dimensions: list[str]
    transform: Callable[[pd.DataFrame, pd.Index], Inputs]
    predict: Callable[[NDArray, NDArray], NDArray]
    explain: Callable[[NDArray, NDArray], ShapValues]
    group: Callable[[NDArray], NDArray]
    window_builder: WindowBuilder | None = None
    background: NDArray | None = None
    background_keys: pd.DataFrame | None = None

    def cache_options(self) -> dict:
        """Fingerprint the same background inputs as ADR 021."""
        return {"background": self.background, "background_keys": self.background_keys}


def checkpoint(models: Path, family: str, fold: int) -> Path:
    """Resolve a repeat-zero or transferred model checkpoint."""
    if fold == -1:
        return models / ("day2_selected.pt" if family == "gru" else TRANSFER_XGBOOST)
    return models / "sensor_fault_fold_models" / f"fold{fold}_{family}.joblib"


def load_frozen_model(
    models: Path, family: str, fold: int, fitting: pd.DataFrame, config: TrainingConfig
) -> FrozenModel:
    """Load the exact saved predictor. A missing checkpoint stops this family."""
    path = checkpoint(models, family, fold)
    saved = load_cached_fold_model(path.parent, fold, family) if fold != -1 else None
    if family == "xgboost":
        pipeline = saved["pipeline"] if saved is not None else joblib.load(path)
        columns = pipeline.feature_names_in_.tolist()
        sensors = [sensor for sensor in SENSORS if sensor in columns]
        generator = EngineFeatures(config, "temporal")
        generator.sensors_ = sensors
        imputer, scaler, estimator = (pipeline[name] for name in ("imputer", "scaler", "regressor"))
        groups = feature_groups(columns, sensors)

        def transform(frame, rows):
            features = generator.transform(frame).loc[rows, columns]
            return scaler.transform(imputer.transform(features)), np.zeros(len(rows), dtype=int)

        return FrozenModel(
            path,
            sensors,
            columns,
            transform,
            lambda inputs, _: estimator.predict(inputs).clip(0),
            lambda inputs, _: explain_tree(estimator, inputs),
            lambda values: group_tree_values(values, groups),
        )

    if saved is not None:
        regressor = saved["regressor"]
        builder, networks, cap = regressor.builder_, [regressor.network_], regressor.config.rul_cap
    else:
        from aeropredict.deep.bundle import load_deep_bundle

        bundle = load_deep_bundle(path)
        if bundle.state["architecture"] != "gru":
            raise ValueError("ADR 023 transfer requires the saved ADR 012 GRU")
        builder, networks, cap = bundle.builder, bundle.networks, bundle.state["rul_cap"]
    background, keys = fitting_background(builder, fitting, fitting["unit_id"].unique())
    explainer = WindowExplainer(networks, cap, background)

    def transform(frame, rows):
        windows, mask = builder.transform(frame, rows)
        return windows, mask.sum(axis=1)

    sensors = list(builder.sensors_)
    return FrozenModel(
        path,
        sensors,
        sensors,
        transform,
        lambda inputs, lengths: explainer.predict(inputs, lengths)[1],
        explainer.explain,
        lambda values: group_window_values(values)[0],
        builder,
        background,
        keys,
    )


@dataclass(frozen=True)
class Attribution:
    """Sensor-level signed evidence and its checked corresponding prediction."""

    prediction: float
    values: dict[str, float]
    source: Path


@dataclass
class CacheStats:
    """Row-level reuse, including fresh wall time for projecting remaining GRU work."""

    adr021: int = 0
    adr023: int = 0
    fresh: int = 0
    fresh_seconds: float = 0.0


def _store(
    records: dict[PointKey, Attribution],
    model: FrozenModel,
    points: pd.DataFrame,
    values: ShapValues,
    path: Path,
    positions: NDArray,
) -> None:
    contributions = model.group(values.values[positions])
    for key, prediction, grouped in zip(
        points[POINT_KEY].itertuples(index=False, name=None),
        values.prediction[positions],
        contributions,
        strict=True,
    ):
        records[key] = Attribution(
            float(prediction), dict(zip(model.sensors, grouped, strict=True)), path
        )


def _legacy_inputs(
    model: FrozenModel, validation: pd.DataFrame, points: pd.DataFrame, fault_sensor: str | None
) -> Inputs:
    if fault_sensor is None:
        return model.transform(validation, points.index)
    builder = model.window_builder
    if builder is None:
        raise ValueError("The ADR 021 fault cache uses raw GRU windows")
    raw, cycles = raw_windows(validation, model.sensors, builder.window, points.index)
    lengths = np.minimum(cycles, builder.window)
    injected = inject_windows(
        raw, [model.sensors.index(fault_sensor)], "zero", np.zeros(len(model.sensors)), lengths
    )
    return scale_windows(builder.scaler_, injected), lengths


def explain_points(
    model: FrozenModel,
    validation: pd.DataFrame,
    points: pd.DataFrame,
    cache_path: Path,
    legacy_points: pd.DataFrame,
    legacy_path: Path,
    stats: CacheStats,
    deadline: float,
    *,
    fault_sensor: str | None = None,
    clean_validation: pd.DataFrame | None = None,
) -> dict[PointKey, Attribution]:
    """Reuse matching prior points, then explain and atomically cache only the missing batch."""
    by_key: dict[PointKey, Attribution] = {}
    if points.empty:
        return by_key
    digest = digest_file(model.path)
    legacy_keys = pd.MultiIndex.from_frame(legacy_points[POINT_KEY])
    positions = legacy_keys.get_indexer(pd.MultiIndex.from_frame(points[POINT_KEY]))
    shared = positions >= 0
    if shared.any() and legacy_path.is_file():
        old_validation = validation if clean_validation is None else clean_validation
        inputs, _ = _legacy_inputs(model, old_validation, legacy_points, fault_sensor)
        prior = read_matching_values(
            legacy_path, legacy_points, model.dimensions, digest, inputs, **model.cache_options()
        )
        if prior is not None:
            _store(by_key, model, points.loc[shared], prior, legacy_path, positions[shared])
            stats.adr021 += int(shared.sum())

    missing = points.loc[
        [key not in by_key for key in points[POINT_KEY].itertuples(index=False, name=None)]
    ]
    if not missing.empty:
        inputs, lengths = model.transform(validation, missing.index)

        def compute():
            if perf_counter() >= deadline:
                raise TimeoutError("ADR 023 time budget reached")
            return model.explain(inputs, lengths)

        start = perf_counter()
        values, hit = cached_values(
            cache_path, missing, model.dimensions, digest, inputs, compute, **model.cache_options()
        )
        if hit:
            stats.adr023 += len(missing)
        else:
            stats.fresh += len(missing)
            stats.fresh_seconds += perf_counter() - start
        _store(by_key, model, missing, values, cache_path, np.arange(len(missing)))
    return by_key
