"""Turn forecast paths of a health index into RUL estimates and an approximate interval."""

import numpy as np
from numpy.typing import NDArray

HORIZON = 200


def first_crossing(paths: NDArray[np.floating], threshold: float) -> NDArray[np.int64]:
    """First step (1-based) at which each path is at or below ``threshold``.

    ``paths`` has shape (cutoffs, horizon). A path that never crosses within the horizon gets
    ``HORIZON``, so the result lies in [1, HORIZON] and RUL equals the step index.
    """
    paths = np.asarray(paths, dtype=float)
    below = paths <= threshold
    reached = below.any(axis=1)
    first = below.argmax(axis=1) + 1
    return np.where(reached, first, HORIZON).astype(np.int64)


def rul_from_quantiles(
    quantiles: NDArray[np.floating],
    levels: tuple[float, ...],
    threshold: float,
    interval: tuple[float, float] = (0.1, 0.9),
) -> dict[str, NDArray[np.int64]]:
    """RUL and interval from quantile paths of shape (cutoffs, horizon, len(levels)).

    The estimate uses the median path. The lower RUL bound is the crossing of the low quantile
    path and the upper bound that of the high quantile path. This is an approximation, not
    the distribution of the first-passage time (ADR 013).
    """
    quantiles = np.asarray(quantiles, dtype=float)

    def path(level: float) -> NDArray[np.floating]:
        return quantiles[:, :, int(np.argmin(np.abs(np.asarray(levels) - level)))]

    rul = first_crossing(path(0.5), threshold)
    low = first_crossing(path(interval[0]), threshold)
    high = first_crossing(path(interval[1]), threshold)
    return {
        "rul": rul,
        "rul_lo": np.minimum(np.minimum(low, high), rul),
        "rul_hi": np.maximum(np.maximum(low, high), rul),
    }
