"""Causal sensor fault injection on raw (unscaled) sensor values (ADR 018).

A fault is applied at evaluation time only, to the input window of an already fitted model.
Every function works on raw values and never looks past the step it writes: the value of a
faulty step depends on the same sensor's value at that step and at earlier steps only (the
freeze fault holds the value at the fault onset). Nothing here touches training data.
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.data.ingestion import KEYS

FAULTS = ("freeze", "zero", "noise", "drift", "scale")
FAULT_CODES = {"freeze": "F1", "zero": "F2", "noise": "F3", "drift": "F4", "scale": "F5"}
FAULT_LABELS = {
    "freeze": "F1 freeze",
    "zero": "F2 zero",
    "noise": "F3 noise",
    "drift": "F4 drift",
    "scale": "F5 scale",
}
FAULT_STEPS = 15  # the fault is active in the last 15 steps of the window
NOISE_SIGMAS = 3.0  # F3: Gaussian noise with 3 standard deviations of the sensor
DRIFT_SIGMAS_PER_STEP = 0.05  # F4: offset grows by 0.05 standard deviations per cycle
SCALE_FACTOR = 1.05  # F5: calibration error


def sensor_sigma(frame: pd.DataFrame, sensors: list[str]) -> NDArray[np.float64]:
    """Standard deviation (ddof 0) of each sensor over ``frame``: the unit of fault sizes."""
    return frame[sensors].to_numpy(dtype=float).std(axis=0, ddof=0)


def apply_fault(
    values: NDArray[np.floating],
    fault: str,
    sigma: NDArray[np.floating],
    onset: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Return ``values`` (batch, time, sensors) with ``fault`` active from step ``onset``.

    ``sigma`` holds one standard deviation per sensor (the last axis). Steps before ``onset``
    are returned unchanged. The noise fault draws from ``rng`` (required for ``"noise"``).
    The result at step ``t`` depends only on ``values`` at steps up to ``t``.
    """
    if fault not in FAULTS:
        raise ValueError(f"Unknown fault {fault!r}; expected one of {list(FAULTS)}")
    values = np.asarray(values, dtype=float)
    if values.ndim != 3:
        raise ValueError("Expected values of shape (batch, time, sensors)")
    if not 0 <= onset < values.shape[1]:
        raise ValueError(f"onset must lie inside the {values.shape[1]} steps")
    sigma = np.asarray(sigma, dtype=float)
    out = values.copy()
    active = out[:, onset:]
    steps = np.arange(active.shape[1], dtype=float)[None, :, None]
    if fault == "freeze":
        out[:, onset:] = values[:, onset : onset + 1]
    elif fault == "zero":
        out[:, onset:] = 0.0
    elif fault == "noise":
        if rng is None:
            raise ValueError("The noise fault needs a random generator")
        out[:, onset:] = active + rng.normal(size=active.shape) * NOISE_SIGMAS * sigma
    elif fault == "drift":
        out[:, onset:] = active + DRIFT_SIGMAS_PER_STEP * sigma * steps
    else:
        out[:, onset:] = active * SCALE_FACTOR
    return out


def inject_windows(
    windows: NDArray[np.floating],
    columns: list[int],
    fault: str,
    sigma: NDArray[np.floating],
    real_steps: NDArray[np.integer],
    rng: np.random.Generator | None = None,
    steps: int = FAULT_STEPS,
) -> NDArray[np.float64]:
    """Fault the last ``steps`` steps of the ``columns`` sensors of raw windows (N, W, S).

    ``sigma`` has one value per window column and ``real_steps`` gives the number of real
    (non-padded) steps of every window. Edge padding copies the engine's first observation, so
    when that observation is faulty the padded copies are refreshed to match it, exactly as a
    window built from a faulty engine history would be. Every window must hold at least
    ``steps`` real steps.
    """
    windows = np.asarray(windows, dtype=float)
    real_steps = np.asarray(real_steps)
    if (real_steps < steps).any():
        raise ValueError(f"Every window needs at least {steps} real steps to carry the fault")
    out = windows.copy()
    width = windows.shape[1]
    onset = width - steps
    out[:, :, columns] = apply_fault(
        windows[:, :, columns], fault, np.asarray(sigma)[columns], onset, rng
    )
    for row in np.flatnonzero(real_steps < width):
        pad = width - int(real_steps[row])
        out[row, :pad, :] = out[row, pad, :]
    return out


def inject_engine(
    frame: pd.DataFrame,
    unit_id: int,
    onset_cycle: int,
    sensors: list[str],
    fault: str,
    sigma: dict[str, float],
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Return ``frame`` with one engine's ``sensors`` faulty from ``onset_cycle`` onward.

    The fault stays active until the end of that engine's history. Rows of other engines and
    rows before the onset are unchanged. Window-building code applied to the result sees the
    same faulty values a deployed system would have seen.
    """
    out = frame.copy()
    engine = out.loc[out["unit_id"] == unit_id].sort_values(list(KEYS))
    if engine.empty:
        raise ValueError(f"Engine {unit_id} is not in the frame")
    positions = np.flatnonzero((engine["cycle"] >= onset_cycle).to_numpy())
    if positions.size == 0:
        return out
    block = engine[sensors].to_numpy(dtype=float)[None]
    faulted = apply_fault(
        block, fault, np.array([sigma[s] for s in sensors]), int(positions[0]), rng
    )[0]
    out.loc[engine.index, sensors] = faulted
    return out
