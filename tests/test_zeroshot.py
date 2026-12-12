import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from aeropredict.config import load_training_config
from aeropredict.data.ingestion import COLUMNS, SENSORS
from aeropredict.zeroshot.forecasters import LEVELS, LinearExtrapolation, make_forecaster
from aeropredict.zeroshot.health_index import HealthIndex, causal_smooth, hi_quality
from aeropredict.zeroshot.rul import HORIZON, first_crossing, rul_from_quantiles


def degrading_fleet(units: range, seed: int = 0, shift: float = 0.0) -> pd.DataFrame:
    """Engines whose first two sensors drift linearly with age; the rest is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in units:
        life = int(rng.integers(80, 120))
        for cycle in range(1, life + 1):
            wear = cycle / life
            values = rng.normal(scale=0.05, size=21) + shift
            values[0] += wear
            values[1] -= 2 * wear
            rows.append((unit, cycle, 0.0, 0.0, 100.0, *values))
    return pd.DataFrame(rows, columns=COLUMNS)


def test_hi_uses_only_fitting_engines() -> None:
    config = load_training_config()
    fitting = degrading_fleet(range(1, 9))
    index = HealthIndex().fit(fitting, config)
    coefficients, threshold = index.model_.coef_.copy(), index.threshold_
    other = degrading_fleet(range(100, 104), seed=5, shift=3.0)  # a very different "validation"
    index.transform(other)
    assert np.array_equal(index.model_.coef_, coefficients)
    assert index.threshold_ == threshold
    state = index.builder_.state()
    kept = fitting[index.sensors]
    assert np.allclose(state["mean"], kept.mean().to_numpy())  # scaling comes from fitting rows
    refit = HealthIndex().fit(fitting, config)
    assert np.allclose(refit.model_.coef_, coefficients)


def test_threshold_ignores_validation_engines() -> None:
    config = load_training_config()
    fitting = degrading_fleet(range(1, 9))
    validation = degrading_fleet(range(50, 54), seed=2)
    alone = HealthIndex().fit(fitting, config).threshold_
    # Fitting on the fitting rows must not change when validation rows exist elsewhere.
    HealthIndex().fit(fitting, config).transform(validation)
    assert HealthIndex().fit(fitting, config).threshold_ == alone
    index = HealthIndex().fit(fitting, config)
    transformed = index.transform(fitting)
    ends = transformed.groupby("unit_id").tail(1)["hi"]
    assert index.threshold_ == pytest.approx(float(np.median(ends)))
    # The smoothed HI the threshold is built from is causal: truncating the future changes nothing.
    first = fitting.loc[fitting["unit_id"] == 1]
    full = index.transform(first)["hi"].to_numpy()
    cut = index.transform(first.iloc[:30])["hi"].to_numpy()
    assert np.allclose(full[:30], cut)


def test_hi_separates_start_from_end() -> None:
    config = load_training_config()
    fitting = degrading_fleet(range(1, 9))
    index = HealthIndex().fit(fitting, config)
    quality = hi_quality(index.transform(fitting), index.threshold_)
    assert quality["gap"].abs().max() <= 10  # crossings land near the true failure


def test_causal_smooth_uses_only_the_past() -> None:
    values = np.array([1.0, 2.0, 3.0, 10.0, 0.0, 0.0])
    smooth = causal_smooth(values, 3)
    assert smooth[0] == 1.0
    assert smooth[1] == 1.5
    assert smooth[3] == pytest.approx((2 + 3 + 10) / 3)
    assert np.array_equal(causal_smooth(values[:4], 3), smooth[:4])


def test_hi_linear_recovers_a_known_linear_decline() -> None:
    context = 1.0 - 0.01 * np.arange(20)  # last value 0.81, falls 0.01 per cycle
    paths = LinearExtrapolation().forecast([context], HORIZON)
    assert paths.shape == (1, HORIZON, len(LEVELS))
    rul = rul_from_quantiles(paths, LEVELS, threshold=0.505)
    assert rul["rul"][0] == 31  # 0.81 - 0.01 * 31 = 0.50 <= 0.505 first at step 31
    assert rul["rul_lo"][0] <= rul["rul"][0] <= rul["rul_hi"][0]
    long_context = np.concatenate([np.full(50, 0.99), context])  # only the last 20 points matter
    assert (
        rul_from_quantiles(LinearExtrapolation().forecast([long_context], HORIZON), LEVELS, 0.505)[
            "rul"
        ][0]
        == 31
    )


def test_rul_is_200_when_the_threshold_is_never_reached() -> None:
    flat = np.full((3, HORIZON, len(LEVELS)), 0.9)
    result = rul_from_quantiles(flat, LEVELS, threshold=0.1)
    assert (result["rul"] == HORIZON).all()
    assert (result["rul_lo"] == HORIZON).all()
    assert (result["rul_hi"] == HORIZON).all()
    assert LinearExtrapolation().forecast([np.array([0.9, 0.95, 1.0])], HORIZON).shape[1] == 200
    rising = rul_from_quantiles(
        LinearExtrapolation().forecast([np.linspace(0.5, 1.0, 20)], HORIZON), LEVELS, 0.1
    )
    assert rising["rul"][0] == HORIZON


def test_interval_orders_the_quantile_crossings() -> None:
    steps = np.arange(1, HORIZON + 1)
    paths = np.stack([1.0 - steps * s for s in (0.02, 0.01, 0.005)], axis=1)[None]  # q10 lowest
    result = rul_from_quantiles(paths, LEVELS, threshold=0.5)
    assert result["rul_lo"][0] == 25 < result["rul"][0] == 50 < result["rul_hi"][0] == 100


def test_first_crossing_is_one_based_and_immediate_crossing_is_step_one() -> None:
    assert first_crossing(np.array([[0.0, 0.0], [1.0, 0.2]]), 0.5).tolist() == [1, 2]


def test_unknown_forecaster_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        make_forecaster("not_a_model")


def test_base_package_imports_without_foundation_packages() -> None:
    """Always runs: block every foundation-model package and import the whole zero-shot code."""
    code = (
        "import sys\n"
        "for name in ('chronos', 'timesfm', 'uni2ts'):\n"
        "    sys.modules[name] = None\n"
        "import aeropredict.zeroshot.health_index, aeropredict.zeroshot.rul\n"
        "import aeropredict.zeroshot.forecasters, aeropredict.zeroshot.evaluation\n"
        "import aeropredict.zeroshot.report, aeropredict.evaluation.cross_validation\n"
        "from aeropredict.zeroshot.forecasters import make_forecaster\n"
        "assert make_forecaster('hi_linear').name == 'hi_linear'\n"
        "try:\n"
        "    make_forecaster('chronos2_uni')\n"
        "except ImportError:\n"
        "    print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_foundation_imports_are_confined_to_the_zeroshot_package() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "aeropredict"
    banned = ("import chronos", "from chronos", "import timesfm", "uni2ts")
    for path in root.rglob("*.py"):
        if "zeroshot" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        assert not any(word in text for word in banned), path


def test_chronos_pipeline_api_when_installed() -> None:
    chronos = pytest.importorskip("chronos")
    assert hasattr(chronos, "Chronos2Pipeline")
    assert len(SENSORS) == 21


def test_v2_threshold_is_the_90th_percentile_and_lets_more_engines_cross() -> None:
    config = load_training_config()
    fitting = degrading_fleet(range(1, 21))
    v1 = HealthIndex().fit(fitting, config)
    v2 = HealthIndex(0.9).fit(fitting, config)
    assert np.allclose(v1.model_.coef_, v2.model_.coef_)  # only the threshold differs
    ends = v2.transform(fitting).groupby("unit_id").tail(1)["hi"]
    assert v2.threshold_ == pytest.approx(float(np.quantile(ends, 0.9)))
    assert v2.threshold_ > v1.threshold_
    crossed = lambda index: hi_quality(index.transform(fitting), index.threshold_)["crossed"].mean()  # noqa: E731
    assert crossed(v2) >= 0.9 > crossed(v1) + 0.2
    with pytest.raises(ValueError):
        HealthIndex(1.0)
