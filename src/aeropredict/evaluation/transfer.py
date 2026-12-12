"""Train on one C-MAPSS subset and score another subset's training engines (ADR 012).

Sensor selection and scaling are learned on the source subset and applied unchanged to the
target. Only the target's *training* file is read: its official test and label files are never
opened here.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import SENSORS, SUBSETS, load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.cross_validation import protocol_folds
from aeropredict.features.engineering import EngineFeatures
from aeropredict.models.baseline import make_regressor, predict_nonnegative

# family -> (model, feature_mode, target): the best FD001 CV variant of each family.
FAMILIES = {
    "xgboost": ("xgboost", "temporal", "piecewise"),
    "mlp": ("mlp", "window", "piecewise"),
    "gru": ("gru", "window", "piecewise"),
    "lstm": ("lstm", "window", "piecewise"),
}
DEEP = ("mlp", "gru", "lstm")
SEEDS = (42, 43, 44)
SELECTION_KEYS = {"mlp": "MLP", "gru": "GRU", "lstm": "LSTM"}
SHIFT_FLAG_STD = 0.5  # descriptive flag only: mean shift in source standard deviations
SHIFT_FLAG_RATIO = (0.5, 2.0)  # descriptive flag only: target std over source std
CLUSTER_WINDOW = 30
CLUSTER_SEED = 42


@dataclass
class TransferPredictor:
    """A model fitted on the source subset with the state it will apply to the target."""

    family: str
    predict: Callable[[pd.DataFrame], pd.Series]
    state: dict = field(default_factory=dict)


def load_training_frame(data: DataConfig, config: TrainingConfig) -> pd.DataFrame:
    """Load and validate one subset's training engines with their RUL labels.

    Only the training file is opened; the subset's test and terminal-label paths are ignored.
    """
    train_path = raw_paths(data.raw_dir, data.subset)[0]
    raw = load_observations(train_path)
    validate_observations(raw, SUBSETS[data.subset][0])
    return add_training_rul(raw, config.rul_cap)


def baseline_predictor(
    family: str, source: pd.DataFrame, config: TrainingConfig
) -> TransferPredictor:
    """Fit a tabular family on the source; features and sensors are never refitted."""
    name, mode, target = FAMILIES.get(family, (family, "temporal", "piecewise"))
    generator = EngineFeatures(config, mode).fit(source)
    model = make_regressor(name, config).fit(generator.transform(source), source[f"rul_{target}"])

    def predict(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(predict_nonnegative(model, generator.transform(frame)), index=frame.index)

    return TransferPredictor(family, predict, {"sensors": list(generator.sensors_)})


def deep_predictor(
    family: str,
    source: pd.DataFrame,
    config: TrainingConfig,
    epochs: int,
    seeds: tuple[int, ...] = SEEDS,
) -> TransferPredictor:
    """Fit a deep family on all source engines for a fixed epoch count; predict the seed mean."""
    from aeropredict.deep.training import DeepRegressor  # needs the optional `dl` extra

    members = [DeepRegressor(family, config, seed).fit(source, epochs) for seed in seeds]

    def predict(frame: pd.DataFrame) -> pd.Series:
        mean = np.mean([member.predict(frame) for member in members], axis=0)
        return pd.Series(mean, index=frame.index)

    return TransferPredictor(family, predict, members[0].builder_.state())


def bundle_predictor(family: str, path: Path) -> TransferPredictor:
    """Wrap a saved seed-ensemble bundle (its scaling and sensors come from the source)."""
    from aeropredict.deep.bundle import load_deep_bundle

    bundle = load_deep_bundle(path)
    return TransferPredictor(family, bundle.predict, bundle.state["window_state"])


def transfer_predictions(
    target: pd.DataFrame, config: TrainingConfig, predictors: dict[str, TransferPredictor]
) -> pd.DataFrame:
    """Score the protocol's cutoffs of the target's training engines, cv_predictions-style.

    Cutoffs come from ``protocol_folds`` on the target, so they equal those of an in-domain
    CV on the same subset (they depend only on seed, repeat, and engine).
    """
    estimates = {family: predictor.predict(target) for family, predictor in predictors.items()}
    frames = []
    for fold in protocol_folds(target, config):
        points = fold.endpoints
        for family, estimate in estimates.items():
            model, mode, label = FAMILIES.get(family, (family, "temporal", "piecewise"))
            frames.append(
                pd.DataFrame(
                    {
                        "unit_id": points["unit_id"].to_numpy(),
                        "fold": fold.fold,
                        "repeat": fold.repeat,
                        "cutoff_cycle": points["cycle"].to_numpy(),
                        "true_rul": points["rul"].to_numpy(),
                        "model": model,
                        "feature_mode": mode,
                        "target": label,
                        "predicted_rul": estimate.loc[points.index].to_numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def final_epochs(selection_path: Path, family: str) -> int:
    """Day 2 fixed epoch count of a deep family (median CV best epoch)."""
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    return int(selection["family_best"][SELECTION_KEYS[family]]["final_epochs"])


def sensor_shift_report(
    source: pd.DataFrame, target: pd.DataFrame, sensors: list[str]
) -> pd.DataFrame:
    """Compare every sensor's distribution in source and target; flags are descriptive only."""
    rows = []
    for sensor in SENSORS:
        s, t = source[sensor].to_numpy(), target[sensor].to_numpy()
        source_std = float(np.std(s))
        shift = (float(np.mean(t)) - float(np.mean(s))) / source_std if source_std > 0 else np.nan
        ratio = float(np.std(t)) / source_std if source_std > 0 else np.nan
        constant_target = int(target[sensor].nunique()) <= 1
        flags = []
        if sensor in sensors and constant_target:
            flags.append("constant_in_target")
        if sensor in sensors and not constant_target:
            if abs(shift) > SHIFT_FLAG_STD:
                flags.append("mean_shifted")
            if not SHIFT_FLAG_RATIO[0] <= ratio <= SHIFT_FLAG_RATIO[1]:
                flags.append("spread_changed")
        rows.append(
            {
                "sensor": sensor,
                "used_by_models": sensor in sensors,
                "source_mean": float(np.mean(s)),
                "source_std": source_std,
                "target_mean": float(np.mean(t)),
                "target_std": float(np.std(t)),
                "mean_shift_in_source_std": shift,
                "std_ratio": ratio,
                "ks_statistic": float(ks_2samp(s, t).statistic),
                "target_unique_values": int(target[sensor].nunique()),
                "flags": ",".join(flags),
            }
        )
    return pd.DataFrame(rows)


def infer_failure_clusters(
    target: pd.DataFrame, sensors: list[str], window: int = CLUSTER_WINDOW, seed: int = CLUSTER_SEED
) -> tuple[pd.DataFrame, dict]:
    """Split engines in two groups by their sensor slopes over the last ``window`` cycles.

    The target has no fault label. The groups are *inferred clusters* (``A`` is the larger),
    described after the fact from end-of-life behaviour; they are not fault types.
    Returns a table of ``unit_id, cluster, lifetime`` and a description of the split.
    """
    units, slopes = [], []
    for unit, group in target.sort_values(["unit_id", "cycle"]).groupby("unit_id"):
        tail = group.tail(window)
        x = tail["cycle"].to_numpy(dtype=float)
        slopes.append([np.polyfit(x, tail[s].to_numpy(dtype=float), 1)[0] for s in sensors])
        units.append(unit)
    matrix = StandardScaler().fit_transform(np.asarray(slopes))
    labels = KMeans(2, n_init=10, random_state=seed).fit_predict(matrix)
    larger = int(np.bincount(labels).argmax())
    names = np.where(labels == larger, "A", "B")
    lifetime = target.groupby("unit_id")["cycle"].max().loc[units].to_numpy()
    table = pd.DataFrame({"unit_id": units, "cluster": names, "lifetime": lifetime})
    means = pd.DataFrame(matrix, columns=sensors).groupby(names).mean()
    gap = (means.loc["B"] - means.loc["A"]).abs().sort_values(ascending=False)
    description = {
        "window": window,
        "silhouette": float(silhouette_score(matrix, labels)),
        "sizes": table["cluster"].value_counts().to_dict(),
        "mean_lifetime": table.groupby("cluster")["lifetime"].mean().round(1).to_dict(),
        "most_separating_sensors": {s: round(float(v), 2) for s, v in gap.head(4).items()},
        "label": "inferred clusters from end-of-life sensor slopes, not fault types",
    }
    return table, description
