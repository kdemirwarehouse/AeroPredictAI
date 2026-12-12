"""Health index (HI): a linear score fitted on fitting engines, smoothed causally (ADR 013)."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression

from aeropredict.config import TrainingConfig
from aeropredict.data.ingestion import KEYS
from aeropredict.deep.windows import WindowBuilder

HEALTHY_CYCLES = 30
FAILING_CYCLES = 10
SMOOTHING = 5
THRESHOLD_QUANTILE_V1 = 0.5
THRESHOLD_QUANTILE_V2 = 0.9


def causal_smooth(values: NDArray[np.floating], span: int = SMOOTHING) -> NDArray[np.float64]:
    """Moving average over the current and previous ``span - 1`` points (shorter at the start)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    index = np.arange(1, values.size + 1)
    start = np.maximum(index - span, 0)
    return (cumulative[index] - cumulative[start]) / (index - start)


class HealthIndex:
    """Linear HI trained to be 1 early in life and 0 just before failure.

    ``fit`` uses only the supplied (fitting) engines: the first ``HEALTHY_CYCLES`` cycles are
    labelled 1, the last ``FAILING_CYCLES`` cycles 0, and the cycles between are ignored. The
    failure threshold is a quantile of the smoothed HI at each fitting engine's last cycle: the
    median in ADR 013 (v1, the default) and the 90th percentile in ADR 014 (v2).
    """

    def __init__(self, threshold_quantile: float = THRESHOLD_QUANTILE_V1) -> None:
        if not 0.0 < threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must lie in (0, 1)")
        self.threshold_quantile = threshold_quantile

    def fit(self, fitting: pd.DataFrame, config: TrainingConfig) -> "HealthIndex":
        """Fit sensors, scaling, the regression, and the threshold on fitting engines only."""
        ordered = fitting.sort_values(list(KEYS))
        self.builder_ = WindowBuilder(config).fit(ordered)
        scaled = self.builder_.scaler_.transform(ordered[self.builder_.sensors_])
        cycle = ordered["cycle"].to_numpy()
        last = ordered.groupby("unit_id")["cycle"].transform("max").to_numpy()
        healthy = cycle <= HEALTHY_CYCLES
        failing = cycle > last - FAILING_CYCLES
        keep = healthy ^ failing  # an engine too short to separate both stages drops the overlap
        if not keep.any() or healthy[keep].all() or (~healthy[keep]).all():
            raise ValueError("Need both healthy and failing cycles to fit the health index")
        self.model_ = LinearRegression().fit(scaled[keep], healthy[keep].astype(float))
        smoothed = self._smooth_by_engine(ordered["unit_id"].to_numpy(), self._raw(scaled))
        at_end = cycle == last
        self.threshold_ = float(np.quantile(smoothed[at_end], self.threshold_quantile))
        return self

    @property
    def sensors(self) -> list[str]:
        """Sensors used as HI input (and as covariates for the covariate forecaster)."""
        return list(self.builder_.sensors_)

    def _raw(self, scaled: NDArray[np.floating]) -> NDArray[np.float64]:
        return self.model_.predict(scaled)

    @staticmethod
    def _smooth_by_engine(
        units: NDArray[np.integer], raw: NDArray[np.floating]
    ) -> NDArray[np.float64]:
        out = np.empty(len(raw))
        starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
        for begin, end in zip(starts, np.r_[starts[1:], len(units)], strict=True):
            out[begin:end] = causal_smooth(raw[begin:end])
        return out

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the frame's keys with smoothed ``hi`` and the scaled sensors, sorted by engine."""
        ordered = frame.sort_values(list(KEYS))
        scaled = self.builder_.scaler_.transform(ordered[self.builder_.sensors_])
        hi = self._smooth_by_engine(ordered["unit_id"].to_numpy(), self._raw(scaled))
        result = pd.DataFrame(scaled, columns=self.sensors, index=ordered.index)
        result.insert(0, "hi", hi)
        result.insert(0, "cycle", ordered["cycle"].to_numpy())
        result.insert(0, "unit_id", ordered["unit_id"].to_numpy())
        return result


def threshold_crossing_cycles(transformed: pd.DataFrame, threshold: float) -> pd.Series:
    """First cycle at which each engine's smoothed HI is at or below ``threshold`` (NaN if never)."""
    below = transformed.loc[transformed["hi"] <= threshold]
    first = below.groupby("unit_id")["cycle"].min()
    return first.reindex(transformed["unit_id"].unique())


def hi_quality(transformed: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per-engine gap between the threshold-crossing cycle and the true failure cycle.

    ``gap`` is crossing minus failure: negative means the HI crosses early, positive late.
    Engines whose HI never crosses have a NaN crossing and are counted as ``crossed = False``.
    """
    failure = transformed.groupby("unit_id")["cycle"].max()
    crossing = threshold_crossing_cycles(transformed, threshold)
    table = pd.DataFrame({"failure_cycle": failure, "crossing_cycle": crossing})
    table["crossed"] = table["crossing_cycle"].notna()
    table["gap"] = table["crossing_cycle"] - table["failure_cycle"]
    return table
