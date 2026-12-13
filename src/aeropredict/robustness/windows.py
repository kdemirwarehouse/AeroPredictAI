"""Raw (unscaled) causal windows and their scaling, for fault injection before scaling."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.data.ingestion import KEYS
from aeropredict.deep.windows import FrozenScaler, engine_windows


def raw_windows(
    frame: pd.DataFrame, sensors: list[str], window: int, rows: pd.Index | None = None
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Windows (N, W, S) of raw sensor values ending at ``rows`` (default every row).

    Same construction as ``WindowBuilder.transform`` (edge padding with the engine's first
    observation) but unscaled and in float64. Also returns the cycle number of each window's
    last step; ``min(cycle, window)`` is its count of real steps.
    """
    if not frame.index.is_unique or frame.duplicated(list(KEYS)).any():
        raise ValueError("Windowing requires unique row indices and engine cycles")
    wanted = frame.index if rows is None else pd.Index(rows)
    ordered = frame.sort_values(list(KEYS))
    values = ordered[sensors].to_numpy(dtype=float)
    position = pd.Series(np.arange(len(ordered)), index=ordered.index)
    windows = np.empty((len(ordered), window, len(sensors)), dtype=float)
    units = ordered["unit_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    for begin, end in zip(starts, np.r_[starts[1:], len(ordered)], strict=True):
        windows[begin:end] = engine_windows(values[begin:end], window)[0]
    take = position.loc[wanted].to_numpy()
    return windows[take], ordered["cycle"].to_numpy()[take].astype(np.int64)


def real_step_counts(cycles: NDArray[np.integer], window: int) -> NDArray[np.int64]:
    """Number of real (non-padded) steps of windows that end at ``cycles``."""
    return np.minimum(np.asarray(cycles), window).astype(np.int64)


def padding_mask(cycles: NDArray[np.integer], window: int) -> NDArray[np.bool_]:
    """True for real steps of each window, shape (N, W), as ``engine_windows`` builds it."""
    first_real = window - real_step_counts(cycles, window)
    return np.arange(window)[None, :] >= first_real[:, None]


def scale_windows(scaler: FrozenScaler, windows: NDArray[np.floating]) -> NDArray[np.float32]:
    """Impute and standardise raw windows (N, W, S) with fitted parameters, as float32."""
    flat = scaler.transform(np.asarray(windows, dtype=float).reshape(-1, windows.shape[-1]))
    return flat.reshape(windows.shape).astype(np.float32)
