"""Operating-condition normalization for multi-condition subsets (ADR 015).

FD002 and FD004 mix six flight conditions, so a sensor's level depends on the condition more
than on wear. The condition of every row is inferred from the three setting columns with
KMeans, and each sensor is standardised with the mean and standard deviation of its own
condition. Everything is learned from the fitting engines only.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from aeropredict.data.ingestion import SENSORS, SETTINGS

N_CONDITIONS = 6  # from the C-MAPSS documentation (FD002 and FD004), not from the data
RANDOM_STATE = 42
CONSTANT_TOLERANCE = 1e-8  # relative: float noise (about 1e-15) must count as a zero spread
SUFFIX = "+opnorm"


class OperatingConditionNormalizer:
    """Cluster settings into conditions and z-score each sensor within its condition."""

    def __init__(self, n_conditions: int = N_CONDITIONS, random_state: int = RANDOM_STATE) -> None:
        self.n_conditions = n_conditions
        self.random_state = random_state

    def fit(self, fitting: pd.DataFrame) -> "OperatingConditionNormalizer":
        """Learn the condition centres and per-condition sensor statistics from ``fitting``."""
        self.kmeans_ = KMeans(
            n_clusters=self.n_conditions, random_state=self.random_state, n_init=10
        ).fit(fitting[list(SETTINGS)].to_numpy(dtype=float))
        labels = self.kmeans_.labels_
        sensors = fitting[list(SENSORS)].to_numpy(dtype=float)
        mean = np.zeros((self.n_conditions, len(SENSORS)))
        std = np.ones((self.n_conditions, len(SENSORS)))
        for condition in range(self.n_conditions):
            rows = sensors[labels == condition]
            if len(rows):
                mean[condition] = np.nanmean(rows, axis=0)
                spread = np.nanstd(rows, axis=0)
                scale = np.maximum(1.0, np.abs(mean[condition]))
                std[condition] = np.where(spread > CONSTANT_TOLERANCE * scale, spread, 1.0)
        self.mean_, self.std_ = mean, std
        return self

    def conditions(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the nearest fitted condition of every row."""
        if not hasattr(self, "kmeans_"):
            raise ValueError("OperatingConditionNormalizer must be fitted first")
        return self.kmeans_.predict(frame[list(SETTINGS)].to_numpy(dtype=float))

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a copy whose sensor columns are z-scored within each row's condition."""
        labels = self.conditions(frame)
        values = frame[list(SENSORS)].to_numpy(dtype=float)
        result = frame.copy()
        result[list(SENSORS)] = (values - self.mean_[labels]) / self.std_[labels]
        return result
