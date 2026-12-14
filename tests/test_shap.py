"""Synthetic checks for optional explanation support and its input boundaries."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from aeropredict.deep.windows import WindowBuilder
from aeropredict.explain.faithfulness import replace_sensors
from aeropredict.explain.shap_values import (
    BACKGROUND_SIZE,
    TREE_TOLERANCE,
    WindowExplainer,
    explain_tree,
    feature_groups,
    fitting_background,
    group_tree_values,
    group_window_values,
)


def test_base_import_without_shap():
    """Even importing the explanation functions must leave SHAP optional."""
    code = """
import importlib.abc
import sys

class MissingOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"shap", "torch"}:
            raise AssertionError("Eager import of " + fullname)

sys.meta_path.insert(0, MissingOptional())
import aeropredict
from aeropredict.explain import experiment, faithfulness, shap_values
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_sensor_aggregation_preserves_signed_sums():
    pytest.importorskip("shap")
    values = np.array([[1.0, -4.0, 2.0, 8.0], [-1.0, 2.0, 3.0, -4.0]])
    columns = ["sensor_1", "sensor_11", "sensor_1__lag_1", "cycle"]
    groups = feature_groups(columns, ["sensor_1", "sensor_11"])
    grouped = group_tree_values(values, groups)
    np.testing.assert_array_equal(grouped, [[3, -4], [2, 2]])
    np.testing.assert_allclose(grouped.sum(axis=1), values[:, :3].sum(axis=1))

    windows = values.reshape(1, 2, 4)
    by_sensor, by_time = group_window_values(windows)
    np.testing.assert_array_equal(by_sensor, windows.sum(axis=1))
    np.testing.assert_array_equal(by_time, windows.sum(axis=2))
    np.testing.assert_array_equal(by_sensor.sum(axis=1), by_time.sum(axis=1))


def test_exact_tree_additivity_reconstructs_raw_prediction():
    pytest.importorskip("shap")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 3))
    estimator = XGBRegressor(n_estimators=8, max_depth=2, n_jobs=1).fit(x, x[:, 0] * 3)
    explanation = explain_tree(estimator, x[:12])
    np.testing.assert_allclose(
        explanation.baseline + explanation.values.sum(axis=1),
        estimator.predict(x[:12]),
        atol=TREE_TOLERANCE,
        rtol=0,
    )
    np.testing.assert_array_equal(explanation.prediction, estimator.predict(x[:12]).clip(0))


@pytest.mark.parametrize("windowed", [False, True])
def test_deletion_preserves_unselected_sensors_and_features(windowed):
    pytest.importorskip("shap")
    original = (
        np.arange(24, dtype=float).reshape(2, 3, 4)
        if windowed
        else np.arange(8, dtype=float).reshape(2, 4)
    )
    means = np.array([101.0, 102.0, 103.0, 104.0])
    groups = [np.array([0, 2]), np.array([1])]
    selected = np.array([[0], [1]])
    expected = original.copy()
    expected[0, ..., 0] = means[0]
    expected[0, ..., 2] = means[2]
    expected[1, ..., 1] = means[1]
    changed = replace_sensors(original, means, groups, selected)
    np.testing.assert_array_equal(changed, expected)
    assert not np.any(original >= 101)


def test_background_is_seeded_and_uses_only_fitting_engines():
    pytest.importorskip("shap")
    unit = np.repeat([1, 2, 3], 120)
    cycle = np.tile(np.arange(1, 121), 3)
    frame = pd.DataFrame({"unit_id": unit, "cycle": cycle, "sensor_1": 1000 * unit + cycle})
    builder = WindowBuilder.from_state(
        {
            "window": 3,
            "sensors": ["sensor_1"],
            "medians": [0],
            "mean": [0],
            "scale": [1],
        }
    )
    windows, keys = fitting_background(builder, frame, np.array([1, 3]))
    repeated, repeated_keys = fitting_background(builder, frame.iloc[::-1], np.array([3, 1]))
    assert set(keys["unit_id"]) == {1, 3}
    assert len(keys.drop_duplicates()) == BACKGROUND_SIZE
    np.testing.assert_array_equal(windows[:, -1, 0], keys["unit_id"] * 1000 + keys["cycle"])
    np.testing.assert_array_equal(
        windows[:, 0, 0], keys["unit_id"] * 1000 + (keys["cycle"] - 2).clip(lower=1)
    )
    np.testing.assert_array_equal(windows, repeated)
    pd.testing.assert_frame_equal(keys, repeated_keys)


def test_expected_gradients_hold_padding_mask_fixed():
    pytest.importorskip("shap")
    torch = pytest.importorskip("torch")

    class MaskedSum(torch.nn.Module):
        def forward(self, x, mask):
            return (x * mask[:, :, None]).sum(dim=(1, 2))

    background = np.zeros((BACKGROUND_SIZE, 4, 2), dtype=np.float32)
    inputs = np.ones((2, 4, 2), dtype=np.float32)
    lengths = np.array([1, 4])
    result = WindowExplainer([MaskedSum()], 1, background).explain(inputs, lengths)
    np.testing.assert_array_equal(result.values[0, :-1], 0)
    np.testing.assert_allclose(result.residual(), 0, atol=1e-7)
    np.testing.assert_array_equal(result.prediction, [2, 8])
