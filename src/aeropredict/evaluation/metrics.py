"""Common regression metrics for comparable endpoint populations."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def phm_penalties(actual: ArrayLike, predicted: ArrayLike) -> np.ndarray:
    """Return each observation's NASA PHM08 penalty (stronger for late estimates)."""
    truth, estimate = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if truth.ndim != 1 or truth.shape != estimate.shape or truth.size == 0:
        raise ValueError("PHM score requires matching nonempty vectors")
    error = estimate - truth
    exponent = np.where(error > 0, error / 10.0, -error / 13.0)
    return np.expm1(exponent)


def phm_score(actual: ArrayLike, predicted: ArrayLike) -> float:
    """Sum NASA PHM08 penalties, with a stronger penalty for optimistic errors."""
    return float(phm_penalties(actual, predicted).sum())


def regression_metrics(actual: ArrayLike, predicted: ArrayLike) -> dict[str, float]:
    """Compute error in cycles, variance explained, and asymmetric total cost."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "phm_score": phm_score(actual, predicted),
    }
