"""Percentile health score, alarm threshold, and trajectory metrics (ADR 017)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr

from aeropredict.anomaly.detectors import Detector

HEALTHY_CYCLES = 30
ALARM_PERCENTILE = 99.0
SUSTAINED_CYCLES = 5
FALSE_ALARM_RUL = 125


@dataclass(frozen=True)
class ScoreReference:
    """Reference scores of a fitted detector, their percentile map, and the alarm threshold.

    ``percentile`` is the empirical share of reference scores at or below a raw score, so
    0 is as normal as the reference and 1 is more anomalous than all of it. ``exceeds`` is
    true when a raw score is strictly above the 99th percentile of the reference scores.
    """

    sorted_scores: NDArray[np.float64]
    threshold: float

    @classmethod
    def from_scores(cls, scores: NDArray, percentile: float = ALARM_PERCENTILE) -> "ScoreReference":
        """Build the reference from the detector's scores on its own fitting windows."""
        values = np.sort(np.asarray(scores, dtype=np.float64))
        if values.size == 0:
            raise ValueError("Cannot build a score reference from zero windows")
        return cls(values, float(np.percentile(values, percentile)))

    def percentile(self, raw: NDArray) -> NDArray[np.float64]:
        """Map raw scores to [0, 1] by their rank among the reference scores."""
        ranks = np.searchsorted(self.sorted_scores, np.asarray(raw), side="right")
        return ranks / len(self.sorted_scores)

    def exceeds(self, raw: NDArray) -> NDArray[np.bool_]:
        """Return True where the raw score is strictly above the threshold."""
        return np.asarray(raw) > self.threshold


@dataclass(frozen=True)
class FittedDetector:
    """A detector together with the reference that defines its threshold."""

    detector: Detector
    reference: ScoreReference

    def score(self, windows: NDArray) -> NDArray[np.float64]:
        """Raw anomaly scores."""
        return self.detector.score(windows)


def healthy_window_mask(cycles: NDArray, healthy_cycles: int = HEALTHY_CYCLES) -> NDArray[np.bool_]:
    """Rows in the first ``healthy_cycles`` cycles of their engine (cycle numbers start at 1)."""
    return np.asarray(cycles) <= healthy_cycles


def fit_health_detector(
    detector: Detector,
    windows: NDArray,
    cycles: NDArray,
    healthy_cycles: int = HEALTHY_CYCLES,
) -> FittedDetector:
    """Use 1: fit on the healthy windows (cycles 1 to 30) of the fitting engines only.

    ``windows`` and ``cycles`` describe the fitting engines' windows. The reference scores
    are the detector's scores on those same healthy windows.
    """
    healthy = windows[healthy_window_mask(cycles, healthy_cycles)]
    if len(healthy) == 0:
        raise ValueError("No healthy windows to fit on")
    detector.fit(healthy)
    return FittedDetector(detector, ScoreReference.from_scores(detector.score(healthy)))


def fit_ood_detector(detector: Detector, windows: NDArray) -> FittedDetector:
    """Use 2: fit on every window of the fitting engines; the threshold uses those scores."""
    detector.fit(windows)
    return FittedDetector(detector, ScoreReference.from_scores(detector.score(windows)))


def first_run_start(flags: NDArray[np.bool_], length: int = 1) -> int | None:
    """Index where the first run of ``length`` consecutive True values starts, or None."""
    flags = np.asarray(flags, dtype=bool)
    run = 0
    for index, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= length:
            return index - length + 1
    return None


def engine_trajectory_metrics(
    cycle: NDArray, rul: NDArray, health: NDArray, alarm: NDArray
) -> dict[str, float | bool | None]:
    """Per-engine metrics over the whole trajectory, ordered by cycle.

    ``monotonicity`` is the Spearman correlation of the health score with the cycle (NaN when
    the score is constant). Lead times are the true RUL at the first alarm and at the first
    sustained alarm (``SUSTAINED_CYCLES`` consecutive alarm cycles); None when there is none.
    """
    order = np.argsort(cycle)
    cycle, rul, health, alarm = (np.asarray(a)[order] for a in (cycle, rul, health, alarm))
    constant = len(np.unique(health)) < 2
    monotonic = np.nan if constant else float(spearmanr(health, cycle).statistic)
    first = first_run_start(alarm, 1)
    sustained = first_run_start(alarm, SUSTAINED_CYCLES)
    return {
        "monotonicity": monotonic,
        "alarmed": first is not None,
        "lead_time": None if first is None else float(rul[first]),
        "sustained_lead_time": None if sustained is None else float(rul[sustained]),
        "first_alarm_false": first is not None and bool(rul[first] > FALSE_ALARM_RUL),
    }


def summarize_engines(rows: pd.DataFrame) -> dict[str, float]:
    """Aggregate ``engine_trajectory_metrics`` rows (one per engine) into reported numbers."""
    alarmed = rows[rows["alarmed"].astype(bool)]
    sustained = rows["sustained_lead_time"].dropna()
    return {
        "engines": int(len(rows)),
        "monotonicity_mean": float(rows["monotonicity"].mean()),
        "monotonicity_median": float(rows["monotonicity"].median()),
        "alarmed_share": float(rows["alarmed"].astype(bool).mean()),
        "lead_time_mean_alarmed": float(alarmed["lead_time"].mean()) if len(alarmed) else np.nan,
        "lead_time_median_alarmed": float(alarmed["lead_time"].median())
        if len(alarmed)
        else np.nan,
        "lead_time_mean_all": float(rows["lead_time"].fillna(0.0).mean()),
        "first_alarm_false_share": float(rows["first_alarm_false"].astype(bool).mean()),
        "sustained_alarmed_share": float(len(sustained) / len(rows)),
        "sustained_lead_time_median": float(sustained.median()) if len(sustained) else np.nan,
        "sustained_lead_time_mean": float(sustained.mean()) if len(sustained) else np.nan,
    }


def false_alarm_rate(rul: NDArray, alarm: NDArray, above: float = FALSE_ALARM_RUL) -> float:
    """Share of points with true RUL above ``above`` that raise an alarm (NaN if none)."""
    mask = np.asarray(rul) > above
    return float(np.asarray(alarm)[mask].mean()) if mask.any() else float("nan")
