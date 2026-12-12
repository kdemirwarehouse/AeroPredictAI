"""Score zero-shot forecasters on one cross-validation fold (ADR 013)."""

import time
from functools import cache

import numpy as np
import pandas as pd

from aeropredict.config import TrainingConfig
from aeropredict.zeroshot.forecasters import LEVELS, Forecaster, make_forecaster
from aeropredict.zeroshot.health_index import (
    THRESHOLD_QUANTILE_V1,
    THRESHOLD_QUANTILE_V2,
    HealthIndex,
)
from aeropredict.zeroshot.rul import HORIZON, rul_from_quantiles

ZS_PREFIX = "zs_"
ZS2_PREFIX = "zs2_"
SHORT_CONTEXT = 10
KEY = {"feature_mode": "health_index", "target": "zero_shot"}
KEY_V2 = {"feature_mode": "health_index_v2", "target": "zero_shot"}


def version_settings(model: str) -> tuple[str, float, dict[str, str]]:
    """Return forecaster name, threshold quantile, and row key for a ``zs_`` or ``zs2_`` model."""
    if model.startswith(ZS2_PREFIX):
        return model.removeprefix(ZS2_PREFIX), THRESHOLD_QUANTILE_V2, KEY_V2
    return model.removeprefix(ZS_PREFIX), THRESHOLD_QUANTILE_V1, KEY


@cache
def _forecaster(name: str) -> Forecaster:
    """Load each forecaster once per process (weights are reused across folds)."""
    return make_forecaster(name)


def zero_shot_fold(
    model: str,
    fitting: pd.DataFrame,
    validation: pd.DataFrame,
    points: pd.DataFrame,
    config: TrainingConfig,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, float]]:
    """Return RUL estimates, extra prediction columns, and timing for one model and fold.

    The HI and its threshold are fitted on ``fitting`` only. Each cutoff's context is the
    smoothed HI up to and including that cycle (causal), forecast in one batch.
    """
    name, quantile, _ = version_settings(model)
    index = HealthIndex(quantile).fit(fitting, config)
    series = index.transform(validation)
    grouped = {int(u): g for u, g in series.groupby("unit_id", sort=False)}
    contexts, covariates = [], []
    for unit, cycle in zip(points["unit_id"], points["cycle"], strict=True):
        history = grouped[int(unit)]
        history = history.loc[history["cycle"] <= cycle]
        contexts.append(history["hi"].to_numpy())
        covariates.append(history[index.sensors].to_numpy())
    start = time.perf_counter()
    paths = _forecaster(name).forecast(contexts, HORIZON, covariates)
    seconds = time.perf_counter() - start
    result = rul_from_quantiles(paths, LEVELS, index.threshold_)
    extra = pd.DataFrame(
        {
            "rul_lo": result["rul_lo"].astype(float) if name != "hi_linear" else np.nan,
            "rul_hi": result["rul_hi"].astype(float) if name != "hi_linear" else np.nan,
            "context_length": [len(c) for c in contexts],
            "threshold": index.threshold_,
        }
    )
    return result["rul"].astype(float), extra, {"fit_seconds": seconds}
