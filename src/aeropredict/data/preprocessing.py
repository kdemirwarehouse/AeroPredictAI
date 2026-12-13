"""Construct RUL labels and publish derivative tables without editing raw data."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import load_observations, load_terminal_labels, raw_paths
from aeropredict.data.validation import save_validation_report, validate_dataset


def add_training_rul(frame: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Add linear and capped targets to complete run-to-failure training trajectories."""
    if cap < 1:
        raise ValueError("RUL cap must be positive")
    lifetime = frame.groupby("unit_id")["cycle"].transform("max")
    linear = lifetime - frame["cycle"]
    return frame.assign(rul_linear=linear, rul_piecewise=linear.clip(upper=cap))


def add_engine_capped_rul(
    frame: pd.DataFrame, caps: Mapping[int, float], column: str = "rul_onset"
) -> pd.DataFrame:
    """Add ``min(true RUL, engine cap)`` as ``column`` for complete training trajectories.

    ``caps`` maps every engine id in ``frame`` to its own cap (ADR 019). A missing engine is an
    error, so an engine can never silently fall back to another cap.
    """
    units = frame["unit_id"]
    missing = set(units.unique()) - set(caps)
    if missing:
        raise ValueError(f"No cap for engines {sorted(missing)[:5]}")
    if any(value < 1 for value in caps.values()):
        raise ValueError("Engine caps must be positive")
    lifetime = frame.groupby("unit_id")["cycle"].transform("max")
    linear = lifetime - frame["cycle"]
    return frame.assign(**{column: np.minimum(linear, units.map(caps).astype(float))})


def terminal_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Select each engine's final observed row, independently of input row order."""
    return frame.loc[frame.groupby("unit_id")["cycle"].idxmax()].sort_values("unit_id")


def attach_terminal_labels(endpoints: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Join official RUL by engine identity and require exact coverage."""
    if set(endpoints["unit_id"]) != set(labels["unit_id"]):
        raise ValueError("Official labels and test endpoints have different engine identifiers")
    return endpoints.merge(labels, on="unit_id", validate="one_to_one", sort=True)


def prepare_dataset(data: DataConfig, training: TrainingConfig) -> None:
    """Validate source files and write split-specific clean and labeled derivatives."""
    train_path, test_path, label_path = raw_paths(data.raw_dir, data.subset)
    train = load_observations(train_path)
    test = load_observations(test_path)
    labels = load_terminal_labels(label_path)
    report = validate_dataset(train, test, labels, data.subset)
    save_validation_report(report, data)
    if report.errors:
        raise ValueError(f"Validation failed. See {data.metrics_dir() / 'validation.md'}")
    interim = data.interim_dir / data.subset
    processed = data.processed_dir / data.subset
    for directory in (interim, processed):
        directory.mkdir(parents=True, exist_ok=True)
    train.to_csv(interim / "train.csv", index=False)
    test.to_csv(interim / "test.csv", index=False)
    add_training_rul(train, training.rul_cap).to_csv(processed / "train.csv", index=False)
    attach_terminal_labels(terminal_observations(test), labels).to_csv(
        processed / "test_endpoints.csv", index=False
    )
