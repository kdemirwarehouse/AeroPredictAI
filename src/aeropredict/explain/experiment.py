"""Run ADR 021 on training histories and saved model state."""

from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import SENSORS
from aeropredict.evaluation.cross_validation import Fold, protocol_folds
from aeropredict.explain.cache import KEYS, cached_values, digest_file
from aeropredict.explain.faithfulness import deletion_test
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
from aeropredict.maintenance.predictions import CACHE_NAME, CHECK_TOLERANCE, load_cached_fold_model
from aeropredict.robustness.faults import FAULT_STEPS, inject_windows
from aeropredict.robustness.windows import raw_windows

RUL_MAX = 150
FAULTS = ("zero", "scale")
TRANSFER_XGBOOST = "transfer_xgboost_temporal_piecewise.joblib"


def evaluation_folds(frame: pd.DataFrame, config: TrainingConfig) -> list[Fold]:
    """Get the five ADR 006 folds of repeat zero."""
    folds = list(takewhile(lambda fold: fold.repeat == 0, protocol_folds(frame, config)))
    if [fold.fold for fold in folds] != list(range(5)):
        raise ValueError("ADR 021 requires the five repeat-zero ADR 006 folds")
    return folds


def points_for(fold: Fold) -> pd.DataFrame:
    """Select held-out cutoffs with true RUL at most 150 and preserve their row labels."""
    selected = fold.endpoints.loc[fold.endpoints["rul"].le(RUL_MAX), ["unit_id", "cycle", "rul"]]
    return selected.rename(columns={"rul": "true_rul"}).assign(fold=fold.fold)[KEYS]


@dataclass
class Batch:
    """Results at one group of cutoffs, together with grouped contributions."""

    model: str
    points: pd.DataFrame
    sensors: list[str]
    explanation: ShapValues
    grouped: np.ndarray
    seconds: float
    cached: bool
    deletion: pd.DataFrame | None = None


def verify_predictions(
    batch: Batch, reference: pd.DataFrame | None, *, transfer: bool = False
) -> float | None:
    """Check our actual clipped predictions against the ADR 020 cycle cache when available."""
    if reference is None:
        return None
    join = ["unit_id", "cycle"] if transfer else KEYS
    column = f"pred_{batch.model}"
    matched = batch.points.merge(
        reference[[*join, column]], on=join, how="left", validate="one_to_one"
    )[column]
    gap = matched.to_numpy() - batch.explanation.prediction
    maximum = float(np.max(np.abs(gap)))
    if not np.isfinite(maximum) or maximum > CHECK_TOLERANCE:
        raise ValueError(f"{batch.model} differs from the ADR 020 cache by {maximum:.6g} cycles")
    return maximum


def cycle_reference(data: DataConfig) -> pd.DataFrame | None:
    """Load cached per-cycle training-history predictions if present."""
    path = data.metrics_dir() / CACHE_NAME
    return pd.read_csv(path) if path.exists() else None


def tree_batch(
    fold: Fold,
    points: pd.DataFrame,
    pipeline,
    model_path: Path,
    config: TrainingConfig,
    output: Path,
    *,
    deletion: bool = True,
) -> Batch:
    """Transform histories using the saved tree pipeline and obtain exact input attributions."""
    start = perf_counter()
    columns = pipeline.feature_names_in_.tolist()
    sensors = [sensor for sensor in SENSORS if sensor in columns]
    groups = feature_groups(columns, sensors)
    # The checkpoint already records the fitting-time feature columns and fitted imputer.
    generator = EngineFeatures(config, "temporal")
    generator.sensors_ = sensors
    features = generator.transform(fold.validation).loc[points.index, columns]
    imputer, scaler, estimator = (pipeline[name] for name in ("imputer", "scaler", "regressor"))
    imputed = imputer.transform(features)
    inputs = scaler.transform(imputed)
    explanation, hit = cached_values(
        output,
        points,
        columns,
        digest_file(model_path),
        inputs,
        lambda: explain_tree(estimator, inputs),
    )
    grouped = group_tree_values(explanation.values, groups)
    result = Batch("xgboost", points, sensors, explanation, grouped, perf_counter() - start, hit)
    if deletion:
        # The scaler stores the fitting means of the imputed temporal columns.
        def predict(replaced, _):
            return estimator.predict(scaler.transform(replaced)).clip(0)

        result.deletion = deletion_test(
            imputed, scaler.mean_, groups, grouped, explanation.prediction, predict
        )
    return result


class WindowBatch:
    """Prepare one fold or transfer ensemble for clean and faulty explanations."""

    def __init__(
        self,
        fitting: pd.DataFrame,
        validation: pd.DataFrame,
        points: pd.DataFrame,
        builder,
        networks: list,
        rul_cap: float,
        path: Path,
        cache: Path,
        prefix: str,
    ) -> None:
        self.fitting = fitting
        self.points = points
        self.builder = builder
        self.sensors = list(builder.sensors_)
        self.model_digest = digest_file(path)
        self.cache = cache
        self.prefix = prefix
        self.inputs, self.mask = builder.transform(validation, points.index)
        self.lengths = self.mask.sum(axis=1)
        self.background, self.background_keys = fitting_background(
            builder, fitting, fitting["unit_id"].unique()
        )
        self.explainer = WindowExplainer(networks, rul_cap, self.background)
        self.validation = validation

    def explain(
        self, inputs: np.ndarray, points: pd.DataFrame, lengths: np.ndarray, suffix: str
    ) -> Batch:
        """Explain or reuse one named scenario."""
        start = perf_counter()
        explanation, hit = cached_values(
            self.cache / f"{self.prefix}_{suffix}.npz",
            points,
            self.sensors,
            self.model_digest,
            inputs,
            lambda: self.explainer.explain(inputs, lengths),
            background=self.background,
            background_keys=self.background_keys,
        )
        grouped, _ = group_window_values(explanation.values)
        return Batch("gru", points, self.sensors, explanation, grouped, perf_counter() - start, hit)

    def clean(self, *, deletion: bool = True) -> Batch:
        """Explain clean inputs and optionally compute model-preserving mean replacements."""
        result = self.explain(self.inputs, self.points, self.lengths, "clean")
        if deletion:
            means = self.builder.scaler_.transform(self.fitting[self.sensors]).mean(axis=0)
            groups = [np.array([i]) for i in range(len(self.sensors))]

            def predict(inputs, rows):
                return self.explainer.predict(inputs.astype(np.float32), self.lengths[rows])[1]

            result.deletion = deletion_test(
                self.inputs, means, groups, result.grouped, result.explanation.prediction, predict
            )
        return result

    def fault_batches(self, deadline: float):
        """Yield matched clean indices and cached or newly computed single-sensor faults."""
        raw, cycles = raw_windows(
            self.validation, self.sensors, self.builder.window, self.points.index
        )
        eligible = cycles >= FAULT_STEPS
        for fault in FAULTS:
            for index, sensor in enumerate(self.sensors):
                if perf_counter() >= deadline:
                    raise TimeoutError("60-minute budget reached while explaining sensor faults")
                injected = inject_windows(
                    raw[eligible],
                    [index],
                    fault,
                    np.zeros(len(self.sensors)),
                    self.lengths[eligible],
                )
                flattened = pd.DataFrame(
                    injected.reshape(-1, len(self.sensors)), columns=self.sensors
                )
                scaled = (
                    self.builder.scaler_.transform(flattened)
                    .reshape(injected.shape)
                    .astype(np.float32)
                )
                yield (
                    fault,
                    index,
                    eligible,
                    self.explain(
                        scaled,
                        self.points.loc[eligible],
                        self.lengths[eligible],
                        f"{fault}_{sensor}",
                    ),
                )


def window_fold(fold: Fold, model_cache: Path, output_cache: Path) -> WindowBatch:
    """Load one saved ADR 018 GRU and preserve its training-time window builder."""
    model_path = model_cache / f"fold{fold.fold}_gru.joblib"
    model = load_cached_fold_model(model_cache, fold.fold, "gru")["regressor"]
    return WindowBatch(
        fold.fitting,
        fold.validation,
        points_for(fold),
        model.builder_,
        [model.network_],
        model.config.rul_cap,
        model_path,
        output_cache,
        f"gru_fold{fold.fold}",
    )


def transfer_batches(source, target, config, models: Path, output: Path):
    """Explain the ADR 012 source checkpoints available locally using FD003 training cutoffs."""
    from aeropredict.deep.bundle import load_deep_bundle

    folds = evaluation_folds(target, config)
    points = pd.concat([points_for(fold) for fold in folds])
    bundle_path = models / "day2_selected.pt"
    if bundle_path.is_file():
        bundle = load_deep_bundle(bundle_path)
        if bundle.state["architecture"] != "gru":
            raise ValueError("ADR 012 transfer explanation requires the saved GRU bundle")
        data = WindowBatch(
            source,
            target,
            points,
            bundle.builder,
            bundle.networks,
            bundle.state["rul_cap"],
            bundle_path,
            output,
            "gru_transfer",
        )
        yield data.clean(deletion=False)
    tree_path = models / TRANSFER_XGBOOST
    if tree_path.is_file():
        # A trusted export of the fitted ADR 012 pipeline from a prior experiment.
        pipeline = joblib.load(tree_path)
        fold = Fold(0, -1, source, target, points)
        yield tree_batch(
            fold,
            points,
            pipeline,
            tree_path,
            config,
            output / "xgboost_transfer.npz",
            deletion=False,
        )
