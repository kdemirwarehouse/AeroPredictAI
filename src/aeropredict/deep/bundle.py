"""Save and reload a fitted deep model (seed ensemble) with its preprocessing.

The file is a ``torch.save`` dictionary of tensors and plain Python values, loaded with
``weights_only=True``. Like the Day 1 bundle, ``predict(observations)`` takes raw observations
and returns one RUL estimate per row. Load bundles only from trusted runs.
"""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aeropredict.deep.models import build_network
from aeropredict.deep.training import DeepRegressor
from aeropredict.deep.windows import WindowBuilder

FORMAT_VERSION = 1


class DeepBundle:
    """Preprocessing plus a seed ensemble of one architecture; predictions are seed means."""

    def __init__(self, state: dict) -> None:
        self.state = state
        self.metadata = state["metadata"]
        self.builder = WindowBuilder.from_state(state["window_state"])
        self.networks = []
        for weights in state["state_dicts"]:
            network = build_network(
                state["architecture"],
                self.builder.window,
                len(self.builder.sensors_),
                state["model_params"],
            )
            network.load_state_dict(weights)
            self.networks.append(network.eval())

    def predict_members(self, observations: pd.DataFrame) -> np.ndarray:
        """Return per-seed estimates with shape (seeds, rows), clipped at zero."""
        windows, mask = self.builder.transform(observations)
        x, m = torch.from_numpy(windows), torch.from_numpy(mask)
        with torch.no_grad():
            scaled = [network(x, m).numpy().astype(np.float64) for network in self.networks]
        return np.maximum(np.stack(scaled) * self.state["rul_cap"], 0.0)

    def predict(self, observations: pd.DataFrame) -> pd.Series:
        """Mean over seeds for every observation, indexed like ``observations``."""
        mean = self.predict_members(observations).mean(axis=0)
        return pd.Series(mean, index=observations.index, name="predicted_rul")

    def predict_interval(
        self,
        observations: pd.DataFrame,
        level: float = 0.9,
        calibration_path: Path | None = None,
        method: str | None = None,
    ) -> pd.DataFrame:
        """Return ``lower``, ``prediction``, ``upper`` per observation with conformal coverage.

        The calibration residuals and the default method are read from
        ``<bundle>_conformal.json`` next to the bundle file unless ``calibration_path`` is given
        (ADR 011; ADR 016 stores ``m4_normalized`` there). ``method`` overrides the stored name,
        for example ``"m1_symmetric"``; every method uses the same residuals. ``level`` is a
        coverage such as 0.9; the lower bound is never below 0.
        """
        from aeropredict.evaluation.conformal import interval_frame, load_calibration

        path = calibration_path or getattr(self, "path", None)
        if path is None:
            raise ValueError("Pass calibration_path, or load the bundle with load_deep_bundle")
        if calibration_path is None:
            path = path.with_name(f"{path.stem}_conformal.json")
        calibration, stored = load_calibration(path)
        frame = interval_frame(
            calibration, method or stored, level, self.predict(observations).to_numpy()
        )
        frame.index = observations.index
        return frame


def bundle_state(
    members: list[DeepRegressor], seeds: list[int], epochs: int, metadata: dict
) -> dict:
    """Collect the state of fitted regressors of one architecture into a saveable dict."""
    first = members[0]
    config = first.config
    return {
        "format_version": FORMAT_VERSION,
        "architecture": first.architecture,
        "model_params": dict(config.deep.models[first.architecture]),
        "window_state": first.builder_.state(),
        "rul_cap": config.rul_cap,
        "seeds": list(seeds),
        "epochs": epochs,
        "state_dicts": [
            {k: v.detach().clone() for k, v in member.network_.state_dict().items()}
            for member in members
        ],
        "versions": {
            "torch": version("torch"),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
        },
        "metadata": metadata,
    }


def save_deep_bundle(state: dict, path: Path) -> None:
    """Write the bundle to ``path`` (parent directories are created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_deep_bundle(path: Path) -> DeepBundle:
    """Reload a bundle written by ``save_deep_bundle``."""
    state = torch.load(path, weights_only=True)
    if state.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported deep bundle format")
    bundle = DeepBundle(state)
    bundle.path = path
    return bundle
