"""Recompute temporal tabular features of faulty sensors for a batch of cutoff rows (ADR 018).

``EngineFeatures`` (ADR 004) builds every feature of one sensor from that sensor's own history,
so a fault on a few sensors changes only their columns. This module rebuilds those columns at
the last step of raw windows, using the same definitions (lags, first difference, rolling mean,
standard deviation, minimum, maximum, and least-squares slope, and an exponential moving average
with ``adjust=False``). The moving average depends on the whole history, so it is corrected
exactly from the clean value: the recursion is linear, so the change at the cutoff is the
weighted sum of the changes inside the window.
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.config import TrainingConfig


def ema_weights(cycles: NDArray[np.integer], width: int, span: int) -> NDArray[np.float64]:
    """Weight of each window step in the final ``ewm(adjust=False)`` value, shape (N, W).

    ``cycles`` are the cutoff cycle numbers (1 is an engine's first observation). With
    ``alpha = 2 / (span + 1)`` the weight of the step ``j`` positions before the last is
    ``alpha (1 - alpha)^j``, except the engine's first observation, whose weight is
    ``(1 - alpha)^j`` because the recursion starts from it. That observation is inside the
    window only when the cycle number is at most ``width``; padded steps (copies, not
    observations) get weight 0.
    """
    alpha = 2.0 / (span + 1.0)
    cycles = np.asarray(cycles)
    back = np.arange(width)[::-1]  # steps before the last, per window position
    weights = np.broadcast_to(alpha * (1.0 - alpha) ** back, (len(cycles), width)).copy()
    for row in np.flatnonzero(cycles <= width):
        first = width - int(cycles[row])
        weights[row, :first] = 0.0
        weights[row, first] = (1.0 - alpha) ** (int(cycles[row]) - 1)
    return weights


def faulty_feature_columns(
    clean: NDArray[np.floating],
    faulty: NDArray[np.floating],
    cycles: NDArray[np.integer],
    sensors: list[str],
    clean_features: pd.DataFrame,
    config: TrainingConfig,
) -> pd.DataFrame:
    """Columns of the temporal feature table that change when ``sensors`` are faulty.

    ``clean`` and ``faulty`` are raw windows (N, W, K) of the K faulted sensors; the rows of
    ``clean_features`` are the same cutoffs (output of ``EngineFeatures.transform``) and
    ``cycles`` their cycle numbers. Every window needs at least the longest rolling window of
    real steps.
    """
    horizon = max(max(config.rolling_windows), max(config.lags) + 1, 2)
    if (np.minimum(np.asarray(cycles), faulty.shape[1]) < horizon).any():
        raise ValueError(f"Every window needs at least {horizon} real steps")
    width = faulty.shape[1]
    weights = ema_weights(cycles, width, config.ema_span)
    columns: dict[str, NDArray[np.float64]] = {}
    for k, sensor in enumerate(sensors):
        x = faulty[:, :, k]
        columns[sensor] = x[:, -1]
        columns[f"{sensor}__diff_1"] = x[:, -1] - x[:, -2]
        columns[f"{sensor}__ema_{config.ema_span}"] = clean_features[
            f"{sensor}__ema_{config.ema_span}"
        ].to_numpy() + ((faulty[:, :, k] - clean[:, :, k]) * weights).sum(axis=1)
        for lag in config.lags:
            columns[f"{sensor}__lag_{lag}"] = x[:, -1 - lag]
        for size in config.rolling_windows:
            segment = x[:, -size:]
            mean = segment.mean(axis=1)
            time = np.arange(size, dtype=float) - (size - 1) / 2.0
            columns[f"{sensor}__mean_{size}"] = mean
            columns[f"{sensor}__std_{size}"] = segment.std(axis=1, ddof=0)
            columns[f"{sensor}__min_{size}"] = segment.min(axis=1)
            columns[f"{sensor}__max_{size}"] = segment.max(axis=1)
            columns[f"{sensor}__slope_{size}"] = ((segment - mean[:, None]) * time).sum(axis=1) / (
                time**2
            ).sum()
    return pd.DataFrame(columns, index=clean_features.index)
