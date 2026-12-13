import dataclasses

import numpy as np
import pandas as pd
import pytest

from aeropredict.config import load_training_config
from aeropredict.data.ingestion import COLUMNS, SENSORS
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.evaluation.cross_validation import (
    evaluate_fold,
    merge_results,
    normalize_fold,
    protocol_folds,
    run_cv,
)
from aeropredict.features.operating_conditions import OperatingConditionNormalizer

CENTRES = [(0, 0.0), (10, 0.25), (20, 0.7), (25, 0.62), (35, 0.84), (42, 0.84)]


def multi_condition_fleet(units: range, seed: int = 0) -> pd.DataFrame:
    """Engines cycling through six conditions; sensors 1 and 2 jump by condition and drift."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in units:
        life = int(rng.integers(60, 90))
        for cycle in range(1, life + 1):
            altitude, mach = CENTRES[int(rng.integers(0, 6))]
            wear = cycle / life
            values = rng.normal(scale=0.05, size=21)
            values[0] += 100 * altitude / 42 + 5 * wear  # condition effect dwarfs wear
            values[1] += 50 * mach + 3 * wear
            values[2] = 7.0  # constant: the filter must remove it after normalization
            rows.append((unit, cycle, altitude, mach, 100.0, *values))
    return pd.DataFrame(rows, columns=COLUMNS)


def condition_gap(frame: pd.DataFrame, labels: np.ndarray, sensor: str) -> float:
    means = frame[sensor].groupby(labels).mean()
    return float(means.max() - means.min())


def test_conditions_and_statistics_come_only_from_fitting_engines() -> None:
    fitting = multi_condition_fleet(range(1, 13))
    validation = multi_condition_fleet(range(50, 54), seed=3).assign(setting_1=5.0)
    normalizer = OperatingConditionNormalizer().fit(fitting)
    centres, mean, std = (
        normalizer.kmeans_.cluster_centers_.copy(),
        normalizer.mean_.copy(),
        normalizer.std_.copy(),
    )
    normalizer.transform(validation)  # transforming other rows must not change anything fitted
    assert np.array_equal(normalizer.kmeans_.cluster_centers_, centres)
    assert np.array_equal(normalizer.mean_, mean) and np.array_equal(normalizer.std_, std)
    labels = normalizer.conditions(fitting)
    first = fitting[SENSORS[0]].to_numpy()
    for condition in range(6):
        rows = first[labels == condition]
        assert normalizer.mean_[condition, 0] == pytest.approx(rows.mean())
        assert normalizer.std_[condition, 0] == pytest.approx(rows.std())
    refit = OperatingConditionNormalizer().fit(fitting)
    assert np.allclose(refit.mean_, mean)  # deterministic and independent of other data


def test_normalization_shrinks_the_gap_between_conditions() -> None:
    fitting = multi_condition_fleet(range(1, 13))
    normalizer = OperatingConditionNormalizer().fit(fitting)
    transformed = normalizer.transform(fitting)
    labels = normalizer.conditions(fitting)
    raw_gap = condition_gap(fitting, labels, SENSORS[0])
    new_gap = condition_gap(transformed, labels, SENSORS[0])
    assert raw_gap > 50 and new_gap < 1e-9 * raw_gap + 1e-6
    # Constant sensors become exactly 0 (std guard), settings and keys are untouched.
    assert (transformed[SENSORS[2]] == 0).all()
    assert transformed[["unit_id", "cycle", "setting_1"]].equals(
        fitting[["unit_id", "cycle", "setting_1"]]
    )
    assert fitting[SENSORS[0]].iloc[0] != transformed[SENSORS[0]].iloc[0]  # copy, not in place


def test_sensor_filter_runs_after_normalization() -> None:
    config = dataclasses.replace(
        load_training_config(), protocol=dataclasses.replace(load_training_config().protocol)
    )
    train = add_training_rul(multi_condition_fleet(range(1, 21)), config.rul_cap)
    fold = next(protocol_folds(train, config))
    from aeropredict.features.engineering import EngineFeatures

    kept = EngineFeatures(config, "snapshot").fit(normalize_fold(fold).fitting).sensors_
    assert SENSORS[2] not in kept and SENSORS[0] in kept
    # The normalized fold keeps indices and engines, so cutoffs still line up.
    normalized = normalize_fold(fold)
    assert normalized.fitting.index.equals(fold.fitting.index)
    assert normalized.validation.index.equals(fold.validation.index)
    assert normalized.endpoints.equals(fold.endpoints)


def test_default_path_is_the_unchanged_pipeline(fleet) -> None:
    config = load_training_config()
    config = dataclasses.replace(
        config, protocol=dataclasses.replace(config.protocol, n_folds=3, n_repeats=1)
    )
    fold = next(protocol_folds(add_training_rul(fleet(units=12), config.rul_cap), config))
    default, _ = evaluate_fold(fold, config, models=("linear_regression",))
    explicit, _ = evaluate_fold(fold, config, models=("linear_regression",), mode_suffix="")
    assert default.equals(explicit)
    assert set(default["feature_mode"]) == {"snapshot", "temporal"}
    suffixed, _ = evaluate_fold(fold, config, models=("linear_regression",), mode_suffix="+opnorm")
    assert set(suffixed["feature_mode"]) == {"snapshot+opnorm", "temporal+opnorm"}
    with pytest.raises(ValueError, match="operating_conditions"):
        run_cv(None, config, operating_conditions="bogus")  # type: ignore[arg-type]


def test_normalized_rows_do_not_replace_raw_rows() -> None:
    old = pd.DataFrame(
        {"model": ["xgboost", "xgboost", "mlp"], "feature_mode": ["temporal", "snapshot", "window"]}
    )
    new = pd.DataFrame({"model": ["xgboost"], "feature_mode": ["temporal+opnorm"]})
    merged = merge_results(old, new)
    assert sorted(merged["feature_mode"]) == ["snapshot", "temporal", "temporal+opnorm", "window"]
    rerun = pd.DataFrame({"model": ["xgboost"], "feature_mode": ["temporal"]})
    assert merge_results(merged, rerun)["feature_mode"].tolist().count("temporal") == 1


def test_float_noise_spread_counts_as_constant_within_a_condition() -> None:
    """A sensor constant inside a condition has std about 1e-15 from rounding, not exactly 0."""
    fitting = multi_condition_fleet(range(1, 13))
    fitting[SENSORS[3]] = (
        1.21 + 0.1 * pd.factorize(fitting["setting_1"])[0]
    )  # constant per condition
    normalizer = OperatingConditionNormalizer().fit(fitting)
    assert (normalizer.std_[:, 3] == 1.0).all()
    shifted = fitting.iloc[:1].copy()
    shifted[SENSORS[3]] += 0.04  # one unseen value must not become a z-score of 1e10
    assert abs(normalizer.transform(shifted)[SENSORS[3]].iloc[0]) < 1.0


def test_zero_shot_models_reject_normalization() -> None:
    with pytest.raises(ValueError, match="Zero-shot"):
        run_cv(None, load_training_config(), ("zs2_hi_linear",), "normalized")  # type: ignore[arg-type]
