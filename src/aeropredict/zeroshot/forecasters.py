"""Common forecaster interface: ``forecast(contexts, horizon) -> quantile paths``.

Foundation-model packages are imported lazily inside each class, so this module imports in
any environment. Every forecaster returns an array of shape (n_series, horizon, len(LEVELS))
for the quantile levels in ``LEVELS``, from a batch of one-dimensional health-index contexts.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

LEVELS = (0.1, 0.5, 0.9)
BATCH_SIZE = 64
LINEAR_POINTS = 20

Contexts = Sequence[NDArray[np.floating]]


class Forecaster(Protocol):
    """Forecast a batch of series without fitting on them."""

    name: str

    def forecast(
        self,
        contexts: Contexts,
        horizon: int,
        covariates: Sequence[NDArray[np.floating]] | None = None,
    ) -> NDArray[np.float64]:
        """Return quantile paths, shape (len(contexts), horizon, len(LEVELS)).

        ``covariates`` are optional past-only arrays of shape (len(context), n_covariates).
        """


class LinearExtrapolation:
    """Reference: a straight line through the last ``LINEAR_POINTS`` points, extended."""

    name = "hi_linear"

    def forecast(
        self,
        contexts: Contexts,
        horizon: int,
        covariates: Sequence[NDArray[np.floating]] | None = None,
    ) -> NDArray[np.float64]:
        """Extend each context's fitted line; quantile paths are all the same line."""
        steps = np.arange(1, horizon + 1, dtype=float)
        out = np.empty((len(contexts), horizon, len(LEVELS)))
        for i, context in enumerate(contexts):
            tail = np.asarray(context, dtype=float)[-LINEAR_POINTS:]
            if tail.size < 2:
                line = np.full(horizon, tail[-1] if tail.size else np.nan)
            else:
                slope, intercept = np.polyfit(np.arange(tail.size), tail, 1)
                line = intercept + slope * (tail.size - 1 + steps)
            out[i] = line[:, None]
        return out


def _by_batch(count: int) -> list[slice]:
    return [slice(i, min(i + BATCH_SIZE, count)) for i in range(0, count, BATCH_SIZE)]


class Chronos2:
    """Chronos-2 (``amazon/chronos-2``), optionally with past-only covariates."""

    def __init__(self, use_covariates: bool, checkpoint: str = "amazon/chronos-2") -> None:
        from chronos import Chronos2Pipeline  # optional `fm` environment only

        self.name = "chronos2_cov" if use_covariates else "chronos2_uni"
        self.use_covariates = use_covariates
        self.pipeline = Chronos2Pipeline.from_pretrained(checkpoint, device_map="cpu")

    def forecast(
        self,
        contexts: Contexts,
        horizon: int,
        covariates: Sequence[NDArray[np.floating]] | None = None,
    ) -> NDArray[np.float64]:
        """Predict quantile paths for every context in batches."""
        pieces = []
        for chunk in _by_batch(len(contexts)):
            inputs = []
            for i in range(chunk.start, chunk.stop):
                item: dict = {"target": np.asarray(contexts[i], dtype=np.float32)}
                if self.use_covariates and covariates is not None:
                    past = np.asarray(covariates[i], dtype=np.float32)
                    item["past_covariates"] = {f"s{j}": past[:, j] for j in range(past.shape[1])}
                inputs.append(item)
            quantiles, _ = self.pipeline.predict_quantiles(
                inputs, prediction_length=horizon, quantile_levels=list(LEVELS)
            )
            pieces.extend(np.asarray(q, dtype=float)[0] for q in quantiles)
        return np.stack(pieces)


class TimesFM25:
    """TimesFM 2.5 (``google/timesfm-2.5-200m-pytorch``), univariate; 10/50/90% quantile paths."""

    name = "timesfm25"
    MAX_CONTEXT = 512
    MAX_HORIZON = 256  # the model emits multiples of 128 steps; the first `horizon` are kept

    def __init__(self, checkpoint: str = "google/timesfm-2.5-200m-pytorch") -> None:
        import timesfm  # optional `fm` environment only
        import torch

        torch.set_float32_matmul_precision("high")
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint)
        self.model.compile(
            timesfm.ForecastConfig(
                max_context=self.MAX_CONTEXT,
                max_horizon=self.MAX_HORIZON,
                normalize_inputs=True,
                per_core_batch_size=BATCH_SIZE,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=False,  # the health index can be negative
                fix_quantile_crossing=True,
            )
        )

    def forecast(
        self,
        contexts: Contexts,
        horizon: int,
        covariates: Sequence[NDArray[np.floating]] | None = None,
    ) -> NDArray[np.float64]:
        """Predict quantile paths (covariates are ignored: univariate)."""
        inputs = [np.asarray(c, dtype=np.float32) for c in contexts]
        _, quantiles = self.model.forecast(horizon=horizon, inputs=inputs)
        # columns: mean, then the 0.1 ... 0.9 quantiles
        picked = np.asarray(quantiles, dtype=float)[:, :horizon, [1, 5, 9]]
        return picked[: len(contexts)]


class Moirai2:
    """Moirai 2.0 small (``Salesforce/moirai-2.0-R-small``), univariate quantile forecasts."""

    name = "moirai2"
    CONTEXT = 512

    def __init__(
        self, checkpoint: str = "Salesforce/moirai-2.0-R-small", horizon: int = 200
    ) -> None:
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module  # optional `fm` only

        self.horizon = horizon
        self.model = Moirai2Forecast(
            module=Moirai2Module.from_pretrained(checkpoint),
            prediction_length=horizon,
            context_length=self.CONTEXT,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )

    def forecast(
        self,
        contexts: Contexts,
        horizon: int,
        covariates: Sequence[NDArray[np.floating]] | None = None,
    ) -> NDArray[np.float64]:
        """Predict quantile paths in batches (covariates are ignored: univariate)."""
        if horizon != self.horizon:
            raise ValueError(f"Moirai2 was built for horizon {self.horizon}, got {horizon}")
        levels = list(self.model.module.quantile_levels)
        columns = [int(np.argmin(np.abs(np.asarray(levels) - level))) for level in LEVELS]
        pieces = []
        for chunk in _by_batch(len(contexts)):
            batch = [np.asarray(c, dtype=np.float32) for c in contexts[chunk]]
            out = np.asarray(self.model.predict(batch), dtype=float)  # (b, quantiles, horizon)
            pieces.append(out[:, columns, :].transpose(0, 2, 1))
        return np.concatenate(pieces)


def make_forecaster(name: str) -> Forecaster:
    """Build a forecaster by its ADR 013 name (without the ``zs_`` prefix)."""
    if name == "hi_linear":
        return LinearExtrapolation()
    if name in ("chronos2_uni", "chronos2_cov"):
        return Chronos2(use_covariates=name.endswith("cov"))
    if name == "timesfm25":
        return TimesFM25()
    if name == "moirai2":
        return Moirai2()
    raise ValueError(f"Unknown zero-shot forecaster {name!r}")
