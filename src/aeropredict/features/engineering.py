"""Fit a sensor filter and build features from current and past cycles."""

from typing import Literal

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from aeropredict.config import TrainingConfig
from aeropredict.data.ingestion import KEYS, SENSORS, SETTINGS

FeatureMode = Literal["snapshot", "temporal"]


def sensor_profile(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Measure variance and flag effectively constant, overwhelmingly modal sensors."""
    sensors = frame[list(SENSORS)]
    deviation = sensors.std(ddof=0)
    peak = sensors.abs().max().replace(0, 1)
    mode_share = sensors.apply(lambda col: col.value_counts(normalize=True).iloc[0])
    unique = sensors.nunique()
    relative_std = deviation / peak
    status = pd.Series("retained", index=sensors.columns)
    status.loc[(relative_std <= threshold) & (mode_share >= 0.99)] = "near_constant"
    status.loc[unique <= 1] = "constant"
    return pd.DataFrame(
        {
            "variance": deviation**2,
            "relative_std": relative_std,
            "unique_values": unique,
            "mode_share": mode_share,
            "status": status,
        }
    ).rename_axis("sensor")


class EngineFeatures(BaseEstimator):
    """Train-only sensor selection and deterministic, causal feature transforms."""

    def __init__(self, config: TrainingConfig, mode: FeatureMode) -> None:
        self.config = config
        self.mode = mode

    def fit(self, frame: pd.DataFrame) -> "EngineFeatures":
        """Fit sensor selection on the supplied fitting trajectories."""
        self.sensor_profile_ = sensor_profile(frame, self.config.relative_std_threshold)
        self.sensors_ = self.sensor_profile_.index[
            self.sensor_profile_["status"].eq("retained")
        ].tolist()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return one feature row per observation with its original index and order."""
        check_is_fitted(self, "sensors_")
        if not frame.index.is_unique or frame.duplicated(list(KEYS)).any():
            raise ValueError("Feature construction requires unique row indices and engine cycles")
        snapshots = frame[["cycle", *SETTINGS, *self.sensors_]].astype(float)
        if self.mode == "snapshot" or not self.sensors_:
            return snapshots
        ordered = frame.sort_values(list(KEYS))
        histories = [self._history(group) for _, group in ordered.groupby("unit_id", sort=False)]
        history = pd.concat(histories).reindex(frame.index)
        return pd.concat([snapshots, history], axis=1)

    def _history(self, group: pd.DataFrame) -> pd.DataFrame:
        sensors = group[self.sensors_]
        cycles = group["cycle"].astype(float)
        history = {
            "diff_1": sensors.diff(),
            f"ema_{self.config.ema_span}": sensors.ewm(
                span=self.config.ema_span, adjust=False
            ).mean(),
        }
        for lag in self.config.lags:
            history[f"lag_{lag}"] = sensors.shift(lag)
        for window in self.config.rolling_windows:
            rolling = sensors.rolling(window)
            history[f"mean_{window}"] = rolling.mean()
            history[f"std_{window}"] = rolling.std(ddof=0)
            history[f"min_{window}"] = rolling.min()
            history[f"max_{window}"] = rolling.max()
            cycle_variance = cycles.rolling(window).var().replace(0, float("nan"))
            history[f"slope_{window}"] = rolling.cov(cycles).div(cycle_variance, axis=0)
        return pd.concat(
            [values.add_suffix(f"__{name}") for name, values in history.items()], axis=1
        )
