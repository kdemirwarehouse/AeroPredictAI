"""Causal sliding windows of sensor history, fitted on fitting engines only (no torch)."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aeropredict.config import TrainingConfig
from aeropredict.data.ingestion import KEYS
from aeropredict.features.engineering import EngineFeatures


def engine_windows(
    values: NDArray[np.floating], window: int
) -> tuple[NDArray[np.floating], NDArray[np.bool_]]:
    """Build one window per cycle from a single engine's time-ordered matrix.

    ``values`` has shape (cycles, features). Window ``t`` holds rows ``t-window+1 .. t`` and
    never anything later. Where the history is shorter than ``window``, the start is filled
    with the engine's first row (edge padding). The returned mask is True for real steps.
    """
    if window < 1:
        raise ValueError("window must be positive")
    values = np.asarray(values)
    cycles = len(values)
    padded = np.concatenate([np.repeat(values[:1], window - 1, axis=0), values])
    view = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)  # (T, F, W)
    windows = np.ascontiguousarray(view.transpose(0, 2, 1))
    steps = np.arange(cycles)[:, None] - (window - 1) + np.arange(window)[None, :]
    return windows, steps >= 0


class FrozenScaler:
    """Median imputation and standardisation with stored parameters (no scikit-learn)."""

    def __init__(self, medians: list[float], mean: list[float], scale: list[float]) -> None:
        self.medians = np.asarray(medians, dtype=float)
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)

    def transform(self, values: pd.DataFrame | NDArray[np.floating]) -> NDArray[np.float64]:
        """Fill missing values with the fitted medians, then centre and scale."""
        array = np.asarray(values, dtype=float)
        array = np.where(np.isnan(array), self.medians, array)
        return (array - self.mean) / self.scale


class WindowBuilder:
    """Select sensors and scale them on fitting engines, then emit causal windows.

    Sensor selection reuses ``EngineFeatures`` (same filter as the tabular baselines).
    Median imputation and standardisation are fitted on the fitting engines' rows only.
    """

    def __init__(self, config: TrainingConfig | None = None, window: int | None = None) -> None:
        if config is None and window is None:
            raise ValueError("Provide a config or an explicit window length")
        self.config = config
        self.window = window if window is not None else config.deep.window

    def state(self) -> dict:
        """Return the fitted sensors and scaling parameters as plain Python values."""
        imputer, scaler = self.scaler_.named_steps["imputer"], self.scaler_.named_steps["scaler"]
        return {
            "window": self.window,
            "sensors": list(self.sensors_),
            "medians": imputer.statistics_.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict) -> "WindowBuilder":
        """Rebuild a fitted builder from ``state()``."""
        builder = cls(window=state["window"])
        builder.sensors_ = list(state["sensors"])
        builder.scaler_ = FrozenScaler(state["medians"], state["mean"], state["scale"])
        return builder

    def fit(self, fitting: pd.DataFrame) -> "WindowBuilder":
        """Fit the sensor filter and scaler on the fitting engines."""
        self.sensors_ = EngineFeatures(self.config, "snapshot").fit(fitting).sensors_
        if not self.sensors_:
            raise ValueError("No sensor survived the fitting-engine filter")
        self.scaler_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        ).fit(fitting[self.sensors_])
        return self

    @property
    def n_features(self) -> int:
        """Number of sensor channels per time step."""
        return len(self.sensors_)

    def transform(
        self, frame: pd.DataFrame, rows: pd.Index | None = None
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """Return windows (N, W, F) and masks (N, W) in the order of ``rows``.

        ``rows`` selects observations by index label (for example validation cutoffs). Each
        window ends at its row and uses only that engine's current and earlier cycles, so
        the complete validation history can be passed without leaking the future.
        """
        if not hasattr(self, "scaler_"):
            raise ValueError("WindowBuilder must be fitted first")
        if not frame.index.is_unique or frame.duplicated(list(KEYS)).any():
            raise ValueError("Windowing requires unique row indices and engine cycles")
        wanted = frame.index if rows is None else pd.Index(rows)
        ordered = frame.sort_values(list(KEYS))
        scaled = self.scaler_.transform(ordered[self.sensors_]).astype(np.float32)
        position = pd.Series(np.arange(len(ordered)), index=ordered.index)
        windows = np.empty((len(ordered), self.window, scaled.shape[1]), dtype=np.float32)
        masks = np.empty((len(ordered), self.window), dtype=bool)
        units = ordered["unit_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
        for begin, end in zip(starts, np.r_[starts[1:], len(ordered)], strict=True):
            windows[begin:end], masks[begin:end] = engine_windows(scaled[begin:end], self.window)
        take = position.loc[wanted].to_numpy()
        return windows[take], masks[take]


def split_early_stopping_engines(
    fitting_ids: NDArray[np.integer], fraction: float, seed: int
) -> tuple[NDArray[np.integer], NDArray[np.integer]]:
    """Hold out a seeded share of the fitting engines for early stopping.

    Only fitting engine ids are passed in, so the fold's validation engines can never
    enter either side. Returns ``(train_ids, stopping_ids)`` with at least one engine each.
    """
    ids = np.sort(np.unique(fitting_ids))
    if len(ids) < 2:
        raise ValueError("Need at least two fitting engines to hold one out")
    count = min(max(1, round(fraction * len(ids))), len(ids) - 1)
    chosen = np.random.default_rng(seed).choice(len(ids), size=count, replace=False)
    stopping = np.zeros(len(ids), dtype=bool)
    stopping[chosen] = True
    return ids[~stopping], ids[stopping]
