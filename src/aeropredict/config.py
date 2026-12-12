"""Read experiment settings from YAML relative to the project root."""

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Paths and provenance for a C-MAPSS experiment."""

    subset: str
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    sources: tuple[str, ...]
    archive_sha256: str

    def metrics_dir(self) -> Path:
        """Keep experiments for different subsets in separate directories."""
        return self.artifacts_dir / "metrics" / self.subset

    def figures_dir(self) -> Path:
        """Return the subset's figure directory."""
        return self.artifacts_dir / "figures" / self.subset

    def models_dir(self) -> Path:
        """Return the subset's model directory."""
        return self.artifacts_dir / "models" / self.subset


PROTOCOLS = ("repeated_group_cv", "day1_holdout")


@dataclass(frozen=True)
class ProtocolConfig:
    """Evaluation protocol: repeated grouped CV with several cutoffs per validation engine."""

    name: str = "repeated_group_cv"
    n_folds: int = 5
    n_repeats: int = 3
    cutoffs_per_engine: int = 5
    cutoff_rul_range: tuple[int, int] = (5, 200)
    selection_max_rul: int = 150
    bootstrap_resamples: int = 2000

    def __post_init__(self) -> None:
        low, high = self.cutoff_rul_range
        if self.name not in PROTOCOLS:
            raise ValueError(f"Unknown protocol {self.name!r}; expected one of {PROTOCOLS}")
        if self.n_folds < 2 or self.n_repeats < 1 or self.cutoffs_per_engine < 1:
            raise ValueError("Expected n_folds >= 2, n_repeats >= 1, and cutoffs_per_engine >= 1")
        if not 0 <= low < high:
            raise ValueError("Expected an ordered cutoff RUL range 0 <= low < high")
        if self.selection_max_rul <= 0 or self.bootstrap_resamples < 100:
            raise ValueError("Expected selection_max_rul > 0 and bootstrap_resamples >= 100")


@dataclass(frozen=True)
class DeepConfig:
    """Sliding-window and optimisation settings shared by the deep models."""

    window: int = 30
    early_stopping_fraction: float = 0.15
    max_epochs: int = 40
    patience: int = 6
    batch_size: int = 256
    train_window_stride: int = 1
    num_threads: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    models: dict[str, dict[str, object]] = field(
        default_factory=lambda: {
            "mlp": {"hidden": [64, 32], "dropout": 0.1},
            "lstm": {"hidden": 64, "layers": 2, "dropout": 0.2},
            "gru": {"hidden": 64, "layers": 2, "dropout": 0.2},
            "cnn": {"channels": [32, 64, 64], "kernel": 5, "dropout": 0.2},
            "cnn_v2": {"channels": [32, 64, 64], "kernel": 5, "dropout": 0.2},
            "transformer": {
                "d_model": 64,
                "heads": 4,
                "layers": 2,
                "feedforward": 128,
                "dropout": 0.1,
            },
            "patchtst": {
                "patch_len": 6,
                "stride": 3,
                "d_model": 64,
                "heads": 4,
                "layers": 2,
                "feedforward": 128,
                "dropout": 0.1,
            },
        }
    )

    def __post_init__(self) -> None:
        if min(self.window, self.max_epochs, self.patience, self.batch_size) < 1:
            raise ValueError("Window, epochs, patience, and batch size must be positive")
        if self.train_window_stride < 1 or self.num_threads < 0:
            raise ValueError("train_window_stride must be >= 1 and num_threads >= 0 (0 = default)")
        if not 0 < self.early_stopping_fraction < 1:
            raise ValueError("early_stopping_fraction must be in (0, 1)")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid learning rate or weight decay")
        for name, params in self.models.items():
            if not 0 <= float(params.get("dropout", 0.0)) < 1:
                raise ValueError(f"Dropout for {name!r} must be in [0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    """Settings governing the baseline and preprocessing protocol."""

    seed: int
    validation_fraction: float
    validation_cutoff_fractions: tuple[float, float]
    rul_cap: int
    relative_std_threshold: float
    lags: tuple[int, ...]
    rolling_windows: tuple[int, ...]
    ema_span: int
    permutation_repeats: int
    random_forest: dict[str, int | float]
    xgboost: dict[str, int | float]
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    deep: DeepConfig = field(default_factory=DeepConfig)

    def __post_init__(self) -> None:
        low, high = self.validation_cutoff_fractions
        if not (0 < self.validation_fraction < 1 and 0 < low < high < 1):
            raise ValueError("Expected a validation fraction and ordered cutoff bounds in (0, 1)")
        if min(self.rul_cap, self.ema_span, self.permutation_repeats) < 1:
            raise ValueError("RUL cap, EMA span, and permutation repeats must be positive")
        if not 0 <= self.relative_std_threshold < 1:
            raise ValueError("Relative standard deviation threshold must be in [0, 1)")
        for values, minimum in ((self.lags, 1), (self.rolling_windows, 2)):
            if len(set(values)) != len(values) or any(value < minimum for value in values):
                raise ValueError(f"Expected unique values >= {minimum}: {values}")


def project_root() -> Path:
    """Locate configuration from the checkout or an explicit environment override."""
    override = os.environ.get("AEROPREDICT_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in (Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[2]):
        if (candidate / "configs" / "data.yaml").is_file():
            return candidate
    raise FileNotFoundError("Set AEROPREDICT_ROOT to the checkout containing configs/data.yaml")


def load_data_config(subset: str | None = None) -> DataConfig:
    """Load dataset configuration, optionally overriding the selected NASA subset."""
    root = project_root()
    values = yaml.safe_load((root / "configs" / "data.yaml").read_text(encoding="utf-8"))
    for key in ("raw_dir", "interim_dir", "processed_dir", "artifacts_dir"):
        values[key] = root / values[key]
    values["sources"] = tuple(values["sources"])
    values["subset"] = subset or values["subset"]
    return DataConfig(**values)


def load_training_config() -> TrainingConfig:
    """Load reproducible split, feature, and estimator settings."""
    values = yaml.safe_load(
        (project_root() / "configs" / "training.yaml").read_text(encoding="utf-8")
    )
    for key in ("validation_cutoff_fractions", "lags", "rolling_windows"):
        values[key] = tuple(values[key])
    protocol = values.pop("protocol", {})
    if "cutoff_rul_range" in protocol:
        protocol["cutoff_rul_range"] = tuple(protocol["cutoff_rul_range"])
    deep = values.pop("deep", {})
    return TrainingConfig(**values, protocol=ProtocolConfig(**protocol), deep=DeepConfig(**deep))


def dataset_parser(description: str) -> argparse.ArgumentParser:
    """Create the common command-line parser for dataset tasks."""
    from aeropredict.data.ingestion import SUBSETS

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--subset", choices=SUBSETS)
    return parser
