"""Degradation onset of each training engine, used only to build RUL labels (ADR 019).

The detector is the ADR 017 Isolation Forest health score. It is fitted on the first 30 cycles
of the *fitting* engines it is given, and the onset of an engine is the first cycle that starts
a run of five consecutive scores above the 99th percentile of the healthy scores. The functions
take one frame of fitting engines and nothing else, so a validation or test engine can never
influence an onset.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from aeropredict.anomaly.detectors import ISOLATION_FOREST, make_detector
from aeropredict.anomaly.health import (
    HEALTHY_CYCLES,
    SUSTAINED_CYCLES,
    FittedDetector,
    first_run_start,
    fit_health_detector,
)
from aeropredict.config import TrainingConfig
from aeropredict.deep.windows import WindowBuilder

CAP_RANGE = (80, 200)
FALLBACK_CAP = 125
CAP_COLUMNS = ["unit_id", "lifetime", "onset_cycle", "onset_rul", "cap", "alarmed", "clipped"]


def cap_from_onset(
    lifetime: int,
    onset_cycle: int | None,
    cap_range: tuple[int, int] = CAP_RANGE,
    fallback: int = FALLBACK_CAP,
) -> float:
    """Engine cap: true RUL at onset clipped to ``cap_range``; ``fallback`` without an onset."""
    if onset_cycle is None:
        return float(fallback)
    return float(np.clip(lifetime - onset_cycle, cap_range[0], cap_range[1]))


def fit_onset_detector(
    fitting: pd.DataFrame, config: TrainingConfig
) -> tuple[WindowBuilder, FittedDetector]:
    """Fit the sensor filter, scaling, and health detector on the fitting engines only."""
    builder = WindowBuilder(config).fit(fitting)
    windows = builder.transform(fitting)[0]
    detector = fit_health_detector(
        make_detector(ISOLATION_FOREST),
        windows,
        fitting["cycle"].to_numpy(),
        HEALTHY_CYCLES,
    )
    return builder, detector


def fitting_health_scores(fitting: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    """Raw score, health percentile, and alarm flag of every fitting row (row order kept)."""
    builder, fitted = fit_onset_detector(fitting, config)
    raw = fitted.score(builder.transform(fitting)[0])
    return pd.DataFrame(
        {
            "unit_id": fitting["unit_id"].to_numpy(),
            "cycle": fitting["cycle"].to_numpy(),
            "raw_score": raw,
            "health": fitted.reference.percentile(raw),
            "alarm": fitted.reference.exceeds(raw),
            "threshold": fitted.reference.threshold,
        },
        index=fitting.index,
    )


def onset_caps(fitting: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    """One row per fitting engine with its onset and engine-specific cap (ADR 019)."""
    scores = fitting_health_scores(fitting, config)
    rows = []
    for unit, part in scores.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=True):
        lifetime = int(part["cycle"].max())
        start = first_run_start(part["alarm"].to_numpy(), SUSTAINED_CYCLES)
        onset = None if start is None else int(part["cycle"].to_numpy()[start])
        cap = cap_from_onset(lifetime, onset)
        raw_rul = None if onset is None else lifetime - onset
        rows.append(
            {
                "unit_id": int(unit),
                "lifetime": lifetime,
                "onset_cycle": onset,
                "onset_rul": raw_rul,
                "cap": cap,
                "alarmed": onset is not None,
                "clipped": onset is not None and raw_rul != cap,
            }
        )
    return pd.DataFrame(rows, columns=CAP_COLUMNS)


def caps_by_unit(caps: pd.DataFrame) -> Mapping[int, float]:
    """Map engine id to cap."""
    return dict(zip(caps["unit_id"].astype(int), caps["cap"].astype(float), strict=True))
