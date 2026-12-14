"""Compute cycle-valued SHAP attributions on the inputs to a fitted model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.deep.windows import WindowBuilder

SEED = 42
BACKGROUND_SIZE = 200
GRADIENT_DRAWS = 200
TREE_TOLERANCE = 0.001


@dataclass
class ShapValues:
    """Signed input attributions, reference output and the raw and clipped predictions."""

    values: NDArray[np.floating]
    baseline: NDArray[np.floating]
    raw_prediction: NDArray[np.floating]
    prediction: NDArray[np.floating]

    def residual(self) -> NDArray[np.floating]:
        """Return the raw prediction minus its reconstruction, in RUL cycles."""
        return (
            self.raw_prediction
            - self.baseline
            - self.values.reshape(len(self.values), -1).sum(axis=1, dtype=float)
        )


def feature_groups(columns: list[str], sensors: list[str]) -> list[NDArray[np.intp]]:
    """Map a sensor to its current and engineered feature columns, ignoring other inputs."""
    source = np.array([column.split("__", 1)[0] for column in columns])
    return [np.flatnonzero(source == sensor) for sensor in sensors]


def group_tree_values(
    values: NDArray[np.floating], groups: list[NDArray[np.intp]]
) -> NDArray[np.floating]:
    """Add the signed contributions of each sensor's features before taking magnitudes."""
    return np.column_stack([values[:, group].sum(axis=1, dtype=float) for group in groups])


def group_window_values(
    values: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Sum signed (point, time, sensor) values into (point, sensor) and (point, time)."""
    return values.sum(axis=1, dtype=float), values.sum(axis=2, dtype=float)


def fitting_background(
    builder: WindowBuilder, frame: pd.DataFrame, fitting_ids: NDArray[np.integer]
) -> tuple[NDArray[np.float32], pd.DataFrame]:
    """Select exactly 200 causal windows without replacement from the fitting engines."""
    fitting = frame.loc[frame["unit_id"].isin(fitting_ids)].sort_values(["unit_id", "cycle"])
    positions = np.random.default_rng(SEED).choice(len(fitting), BACKGROUND_SIZE, replace=False)
    keys = fitting.iloc[positions][["unit_id", "cycle"]]
    windows, _ = builder.transform(fitting, keys.index)
    return windows, keys


def explain_tree(estimator, inputs: NDArray[np.floating]) -> ShapValues:
    """Explain an XGBoost prediction on the raw output scale with exact TreeSHAP."""
    from shap import TreeExplainer

    explainer = TreeExplainer(
        estimator, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    values = np.asarray(
        explainer.shap_values(inputs, approximate=False, check_additivity=False), dtype=float
    )
    baseline = np.full(len(inputs), np.asarray(explainer.expected_value).item())
    raw = np.asarray(estimator.predict(inputs), dtype=float)
    result = ShapValues(values, baseline, raw, raw.clip(0))
    error = float(np.max(np.abs(result.residual())))
    if not np.isfinite(error) or error > TREE_TOLERANCE:
        raise ValueError(f"TreeSHAP additivity gap {error:.6g} exceeds {TREE_TOLERANCE} cycles")
    return result


class WindowExplainer:
    """Explain a saved GRU or seed ensemble at each query's fixed observed history length."""

    def __init__(self, networks: list, rul_cap: float, background: NDArray[np.float32]) -> None:
        import torch
        from shap import GradientExplainer

        class AtLength(torch.nn.Module):
            """Hold the padding mask fixed along every interpolation path."""

            def __init__(self, members: list, length: int) -> None:
                super().__init__()
                self.members = torch.nn.ModuleList(members)
                self.length = length

            def member_outputs(self, x):
                mask = torch.arange(x.shape[1], device=x.device) >= x.shape[1] - self.length
                mask = mask.expand(len(x), -1)
                return torch.stack([member(x, mask) for member in self.members], dim=1) * rul_cap

            def forward(self, x):
                return self.member_outputs(x).mean(dim=1, keepdim=True)

        self._torch = torch
        self._model = AtLength
        self._networks = networks
        self._background = torch.from_numpy(background)
        self._explainer_type = GradientExplainer
        self._by_length: dict[int, tuple] = {}

    def _get(self, length: int) -> tuple:
        if length not in self._by_length:
            model = self._model(self._networks, length).eval()
            explainer = self._explainer_type(
                model, self._background, batch_size=GRADIENT_DRAWS, local_smoothing=0
            )
            with self._torch.no_grad():
                baseline = float(model(self._background).double().mean())
            self._by_length[length] = model, explainer, baseline
        return self._by_length[length]

    def predict(
        self, inputs: NDArray[np.float32], lengths: NDArray[np.integer]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return raw and per-member-clipped ensemble means for identically masked inputs."""
        raw, clipped = np.empty(len(inputs)), np.empty(len(inputs))
        with self._torch.no_grad():
            for length in np.unique(lengths):
                rows = np.flatnonzero(lengths == length)
                model, _, _ = self._get(int(length))
                # Limit memory use during batched deletion-control predictions.
                for batch in np.array_split(rows, max(1, (len(rows) + 511) // 512)):
                    outputs = (
                        model.member_outputs(self._torch.from_numpy(inputs[batch]))
                        .numpy()
                        .astype(float)
                    )
                    raw[batch] = outputs.mean(axis=1)
                    clipped[batch] = outputs.clip(0).mean(axis=1)
        return raw, clipped

    def explain(self, inputs: NDArray[np.float32], lengths: NDArray[np.integer]) -> ShapValues:
        """Compute expected gradients, using the same random draws for clean and faulty inputs."""
        values = np.empty(inputs.shape, dtype=float)
        reference = np.empty(len(inputs))
        # GradientExplainer seeds NumPy's legacy global generator.
        state = np.random.get_state()
        try:
            for length in np.unique(lengths):
                rows = np.flatnonzero(lengths == length)
                _, explainer, baseline = self._get(int(length))
                # Explain one query at a time so points and paired faults use the same draws,
                # including when the fault subset excludes early cycles.
                for row in rows:
                    query = self._torch.from_numpy(inputs[row : row + 1])
                    result = explainer.shap_values(query, nsamples=GRADIENT_DRAWS, rseed=SEED)
                    values[row] = np.asarray(result).reshape(query.shape)[0]
                reference[rows] = baseline
        finally:
            np.random.set_state(state)
        raw, prediction = self.predict(inputs, lengths)
        return ShapValues(values, reference, raw, prediction)
