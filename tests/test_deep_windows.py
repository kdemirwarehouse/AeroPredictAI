import subprocess
import sys

import numpy as np
import pandas as pd

from aeropredict.config import load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.deep.windows import WindowBuilder, engine_windows, split_early_stopping_engines


def fleet(units: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, units + 1):
        for cycle in range(1, int(rng.integers(40, 60)) + 1):
            rows.append((unit, cycle, 0, 0, 100, 5.0, *rng.normal(size=20)))
    return pd.DataFrame(rows, columns=COLUMNS)


def test_window_never_contains_future_cycles() -> None:
    values = np.arange(20, dtype=float).reshape(20, 1)
    windows, mask = engine_windows(values, 5)
    assert windows.shape == (20, 5, 1) and mask.shape == (20, 5)
    for t in range(20):
        assert windows[t, -1, 0] == t  # last step is the current cycle
        assert windows[t].max() <= t  # nothing later than the current cycle
    altered = values.copy()
    altered[10:] += 1000.0
    changed, _ = engine_windows(altered, 5)
    np.testing.assert_array_equal(changed[:10], windows[:10])


def test_edge_padding_and_mask() -> None:
    values = np.arange(1, 8, dtype=float).reshape(7, 1) * 10
    windows, mask = engine_windows(values, 4)
    np.testing.assert_array_equal(windows[0, :, 0], [10, 10, 10, 10])
    np.testing.assert_array_equal(mask[0], [False, False, False, True])
    np.testing.assert_array_equal(windows[1, :, 0], [10, 10, 10, 20])
    np.testing.assert_array_equal(mask[2], [False, True, True, True])
    np.testing.assert_array_equal(windows[5, :, 0], [30, 40, 50, 60])
    assert mask[3:].all() and mask.sum(axis=1).tolist() == [1, 2, 3, 4, 4, 4, 4]


def test_builder_fits_on_fitting_engines_and_selects_rows() -> None:
    config = load_training_config()
    data = fleet()
    fitting, validation = data[data["unit_id"] <= 4], data[data["unit_id"] > 4]
    builder = WindowBuilder(config).fit(fitting)
    scaled = builder.scaler_.transform(fitting[builder.sensors_])
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-6)
    endpoints = validation.groupby("unit_id").tail(1).index
    windows, mask = builder.transform(validation, endpoints)
    assert windows.shape == (len(endpoints), config.deep.window, builder.n_features)
    assert mask.shape == windows.shape[:2]
    # Shuffling rows must not change the window of a given observation.
    shuffled = validation.sample(frac=1, random_state=1)
    again, _ = builder.transform(shuffled, endpoints)
    np.testing.assert_array_equal(windows, again)
    # Dropping later cycles does not change an earlier observation's window.
    row = validation.index[10]
    truncated = validation.loc[:row]
    np.testing.assert_array_equal(
        builder.transform(validation, pd.Index([row]))[0],
        builder.transform(truncated, pd.Index([row]))[0],
    )


def test_early_stopping_engines_exclude_validation_engines() -> None:
    ids = np.arange(1, 81)
    validation = np.arange(81, 101)
    train, stop = split_early_stopping_engines(ids, 0.15, seed=3)
    assert len(stop) == 12 and len(train) == 68
    assert set(train).isdisjoint(stop) and set(train) | set(stop) == set(ids)
    assert set(stop).isdisjoint(validation) and set(train).isdisjoint(validation)
    np.testing.assert_array_equal(stop, split_early_stopping_engines(ids, 0.15, seed=3)[1])


def test_base_package_imports_without_torch() -> None:
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('torch is blocked')\n"
        "sys.meta_path.insert(0, Block())\n"
        "import aeropredict.config, aeropredict.models.baseline\n"
        "import aeropredict.evaluation.cross_validation, aeropredict.evaluation.benchmark\n"
        "import aeropredict.deep.windows\n"
        "assert 'torch' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
