"""Rule-based sensor checks that need no training (ADR 018).

Three checks run on the raw window of a model input: a sensor repeating the same value for 10
or more cycles (frozen), a raw value of exactly zero, and a raw value outside the minimum and
maximum seen on the fitting engines. The checks are fitted on fitting engines only. A window
raises the rule alarm when any enabled check fires on any sensor.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

REPEAT_CYCLES = 10
MAX_REPEAT_RATE = 0.01  # the repeat check is disabled for sensors that repeat in >1% of windows
CHECKS = ("repeat", "zero", "range")


def repeat_flags(
    windows: NDArray[np.floating], real_steps: NDArray[np.integer], run: int = REPEAT_CYCLES
) -> NDArray[np.bool_]:
    """Per sensor: the last ``run`` raw values of the window are identical (N, S).

    Windows with fewer than ``run`` real steps never fire; edge padding is not an observation.
    """
    windows = np.asarray(windows)
    tail = windows[:, -run:, :]
    same = (tail == tail[:, -1:, :]).all(axis=1)
    return same & (np.asarray(real_steps) >= run)[:, None]


@dataclass(frozen=True)
class SensorRules:
    """Fitted limits and the sensors on which the repeat check is trusted."""

    sensors: tuple[str, ...]
    low: NDArray[np.float64]
    high: NDArray[np.float64]
    repeat_enabled: NDArray[np.bool_]
    repeat_rate: NDArray[np.float64]

    @classmethod
    def fit(
        cls,
        sensors: list[str],
        observations: NDArray[np.floating],
        windows: NDArray[np.floating],
        real_steps: NDArray[np.integer],
    ) -> "SensorRules":
        """Fit on the fitting engines: ``observations`` (rows, S) and their raw ``windows``."""
        observations = np.asarray(observations, dtype=float)
        rate = repeat_flags(windows, real_steps).mean(axis=0)
        return cls(
            tuple(sensors),
            observations.min(axis=0),
            observations.max(axis=0),
            rate <= MAX_REPEAT_RATE,
            rate,
        )

    def sensor_flags(
        self, windows: NDArray[np.floating], real_steps: NDArray[np.integer]
    ) -> dict[str, NDArray[np.bool_]]:
        """Per-check, per-sensor flags of shape (N, S); disabled repeat sensors never fire."""
        windows = np.asarray(windows, dtype=float)
        return {
            "repeat": repeat_flags(windows, real_steps) & self.repeat_enabled[None, :],
            "zero": (windows == 0.0).any(axis=1),
            "range": ((windows < self.low) | (windows > self.high)).any(axis=1),
        }

    def flags(
        self, windows: NDArray[np.floating], real_steps: NDArray[np.integer]
    ) -> dict[str, NDArray[np.bool_]]:
        """Per-check window alarms (N,) and ``any``: some enabled check fired on some sensor."""
        per_sensor = self.sensor_flags(windows, real_steps)
        result = {name: flag.any(axis=1) for name, flag in per_sensor.items()}
        result["any"] = np.logical_or.reduce([result[name] for name in CHECKS])
        return result
