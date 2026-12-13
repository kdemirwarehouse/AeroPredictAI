"""Window representations for the anomaly detectors (NumPy only, no torch)."""

import numpy as np
from numpy.typing import NDArray

SUMMARY_STATISTICS = ("last", "mean", "slope", "std")


def window_summary(windows: NDArray[np.floating]) -> NDArray[np.float64]:
    """Summarise windows (N, W, F) into (N, 4 * F): last value, mean, slope, and std per sensor.

    The slope is the least-squares slope over the window's steps. Columns are grouped by
    statistic, in the order of ``SUMMARY_STATISTICS``, then by sensor. Edge-padded steps are
    used as they are, exactly as the GRU sees them.
    """
    array = np.asarray(windows, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("Expected windows of shape (N, W, F)")
    steps = array.shape[1]
    centred_time = np.arange(steps, dtype=np.float64) - (steps - 1) / 2.0
    denominator = float(np.sum(centred_time**2))
    mean = array.mean(axis=1)
    slope = (
        np.einsum("t,ntf->nf", centred_time, array - mean[:, None, :]) / denominator
        if denominator > 0
        else np.zeros_like(mean)
    )
    return np.concatenate([array[:, -1, :], mean, slope, array.std(axis=1)], axis=1)


def flatten_windows(windows: NDArray[np.floating]) -> NDArray[np.float32]:
    """Flatten windows (N, W, F) into (N, W * F) float32 rows for the autoencoder."""
    array = np.asarray(windows, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError("Expected windows of shape (N, W, F)")
    return array.reshape(len(array), -1)
