import numpy as np
import pandas as pd
import pytest

from aeropredict.config import load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.deep.windows import WindowBuilder
from aeropredict.features.engineering import EngineFeatures
from aeropredict.robustness.checks import SensorRules, repeat_flags
from aeropredict.robustness.faults import (
    FAULT_STEPS,
    FAULTS,
    apply_fault,
    inject_engine,
    inject_windows,
    sensor_sigma,
)
from aeropredict.robustness.tabular import faulty_feature_columns
from aeropredict.robustness.windows import (
    padding_mask,
    raw_windows,
    real_step_counts,
    scale_windows,
)

SIGMA = np.array([2.0, 0.5, 1.0])


def series(batch: int = 3, steps: int = 30, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(100.0, 3.0, size=(batch, steps, 3))


def generator(seed: int = 1) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("fault", FAULTS)
def test_fault_changes_only_steps_from_the_onset(fault: str) -> None:
    values = series()
    out = apply_fault(values, fault, SIGMA, onset=15, rng=generator())
    np.testing.assert_array_equal(out[:, :15], values[:, :15])
    assert not np.allclose(out[:, 16:], values[:, 16:])


def test_fault_values_follow_the_definitions() -> None:
    values = series()
    onset = 15
    frozen = apply_fault(values, "freeze", SIGMA, onset)
    np.testing.assert_array_equal(frozen[:, onset:], np.repeat(values[:, onset : onset + 1], 15, 1))
    assert (apply_fault(values, "zero", SIGMA, onset)[:, onset:] == 0).all()
    drift = apply_fault(values, "drift", SIGMA, onset)
    np.testing.assert_allclose(drift[:, onset] - values[:, onset], 0.0)
    np.testing.assert_allclose(drift[:, -1] - values[:, -1], np.tile(0.05 * SIGMA * 14, (3, 1)))
    np.testing.assert_allclose(
        apply_fault(values, "scale", SIGMA, onset)[:, onset:], values[:, onset:] * 1.05
    )
    noise = apply_fault(values, "noise", SIGMA, onset, generator())[:, onset:] - values[:, onset:]
    assert noise.std(axis=(0, 1)) == pytest.approx(3 * SIGMA, rel=0.35)


def test_noise_needs_a_generator_and_unknown_fault_is_rejected() -> None:
    with pytest.raises(ValueError, match="random generator"):
        apply_fault(series(), "noise", SIGMA, 15)
    with pytest.raises(ValueError, match="Unknown fault"):
        apply_fault(series(), "bias", SIGMA, 15)


@pytest.mark.parametrize("fault", FAULTS)
def test_fault_never_uses_later_values(fault: str) -> None:
    values = series()
    for cut in (16, 20, 29):
        altered = values.copy()
        altered[:, cut:] += 1000.0 * np.arange(1, 1 + 30 - cut)[None, :, None]
        base = apply_fault(values, fault, SIGMA, 15, generator(5))
        again = apply_fault(altered, fault, SIGMA, 15, generator(5))
        np.testing.assert_array_equal(base[:, :cut], again[:, :cut])


@pytest.mark.parametrize("fault", FAULTS)
def test_unfaulted_columns_and_clean_inputs_are_not_changed(fault: str) -> None:
    windows = series(batch=4)
    real = np.full(4, 30)
    none = inject_windows(windows, [], fault, SIGMA, real, generator())
    np.testing.assert_array_equal(none, windows)
    one = inject_windows(windows, [1], fault, SIGMA, real, generator())
    np.testing.assert_array_equal(one[:, :, [0, 2]], windows[:, :, [0, 2]])
    np.testing.assert_array_equal(one[:, : 30 - FAULT_STEPS, 1], windows[:, : 30 - FAULT_STEPS, 1])
    assert not np.array_equal(one[:, -FAULT_STEPS:, 1], windows[:, -FAULT_STEPS:, 1])


def test_faults_that_cannot_change_a_clean_input_leave_it_alone() -> None:
    constant = np.full((2, 30, 3), 7.0)
    np.testing.assert_array_equal(apply_fault(constant, "freeze", SIGMA, 15), constant)
    np.testing.assert_array_equal(apply_fault(np.zeros((2, 30, 3)), "zero", SIGMA, 15), 0.0)


def test_inject_windows_rejects_windows_without_enough_real_steps() -> None:
    with pytest.raises(ValueError, match="at least 15 real steps"):
        inject_windows(series(batch=1), [0], "zero", SIGMA, np.array([14]))


def engines(units: int = 3, cycles: int = 60, seed: int = 4) -> pd.DataFrame:
    """Full C-MAPSS columns; sensors 2 to 4 vary and every other sensor is constant."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, units + 1):
        drift = np.cumsum(rng.normal(0.1, 0.2, size=(cycles, 3)), axis=0)
        for cycle in range(1, cycles + 1):
            live = 100 + drift[cycle - 1] * [1, 2, 3] + rng.normal(size=3)
            sensors = [1.0] * 21
            sensors[1:4] = live
            rows.append((unit, cycle, 0.0, 0.0, 100.0, *sensors))
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.mark.parametrize("fault", [f for f in FAULTS])
@pytest.mark.parametrize("cutoff", [15, 20, 30, 45])
def test_window_injection_matches_injection_into_the_engine_history(
    fault: str, cutoff: int
) -> None:
    frame, sensors = engines(), ["sensor_2", "sensor_3", "sensor_4"]
    sigma = dict(zip(sensors, SIGMA, strict=True))
    unit, columns = 2, [0, 2]
    rows = frame.index[(frame["unit_id"] == unit) & (frame["cycle"] == cutoff)]
    clean, cycles = raw_windows(frame, sensors, 30, rows)
    by_window = inject_windows(
        clean,
        columns,
        fault,
        SIGMA,
        real_step_counts(cycles, 30),
        generator(9) if fault == "noise" else None,
    )
    prefix = frame[frame["cycle"] <= cutoff]  # noise draws then match step for step
    broken = inject_engine(
        prefix,
        unit,
        cutoff - FAULT_STEPS + 1,
        [sensors[c] for c in columns],
        fault,
        sigma,
        generator(9) if fault == "noise" else None,
    )
    by_history, _ = raw_windows(broken, sensors, 30, rows)
    np.testing.assert_allclose(by_window, by_history)
    others = broken[broken["unit_id"] != unit]
    pd.testing.assert_frame_equal(others, prefix[prefix["unit_id"] != unit])


def test_engine_injection_keeps_other_rows_and_earlier_cycles() -> None:
    frame, sensors = engines(), ["sensor_2", "sensor_3"]
    out = inject_engine(frame, 2, 30, ["sensor_3"], "zero", {"sensor_3": 1.0})
    same = ~((out["unit_id"] == 2) & (out["cycle"] >= 30))
    pd.testing.assert_frame_equal(out[same], frame[same])
    assert (out.loc[~same, "sensor_3"] == 0).all()
    pd.testing.assert_series_equal(out["sensor_2"], frame["sensor_2"])
    assert sensor_sigma(frame, sensors).shape == (2,)


def test_window_scaling_matches_the_window_builder(fleet) -> None:
    config = load_training_config()
    data = fleet(units=6)
    builder = WindowBuilder(config).fit(data[data["unit_id"] <= 4])
    validation = data[data["unit_id"] > 4]
    expected, mask = builder.transform(validation)
    raw, cycles = raw_windows(validation, builder.sensors_, config.deep.window)
    scaler = WindowBuilder.from_state(builder.state()).scaler_
    np.testing.assert_allclose(scale_windows(scaler, raw), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(padding_mask(cycles, config.deep.window), mask)


@pytest.mark.parametrize("fault", ["freeze", "drift", "noise", "scale"])
def test_recomputed_temporal_features_match_the_feature_pipeline(fault: str) -> None:
    config = load_training_config()
    frame, sensors = engines(units=4, cycles=70), ["sensor_2", "sensor_3", "sensor_4"]
    features = EngineFeatures(config, "temporal").fit(frame)
    assert features.sensors_ == sensors
    unit, cutoffs = 3, [15, 22, 30, 31, 55]
    rows = frame.index[(frame["unit_id"] == unit) & frame["cycle"].isin(cutoffs)]
    clean_table = features.transform(frame).loc[rows]
    clean, cycles = raw_windows(frame, sensors, 30, rows)
    columns = [0, 2]
    faulty = inject_windows(
        clean,
        columns,
        fault,
        SIGMA,
        real_step_counts(cycles, 30),
        generator(2) if fault == "noise" else None,
    )
    names = [sensors[c] for c in columns]
    recomputed = faulty_feature_columns(
        clean[:, :, columns], faulty[:, :, columns], cycles, names, clean_table, config
    )
    # Reference: run the real pipeline on engine histories that carry the same fault.
    for position, cutoff in enumerate(cutoffs):
        sigma = dict(zip(sensors, SIGMA, strict=True))
        prefix = frame[frame["cycle"] <= cutoff]
        broken = inject_engine(
            prefix,
            unit,
            cutoff - FAULT_STEPS + 1,
            names,
            fault,
            sigma,
            generator(2) if fault == "noise" else None,
        )
        row = broken.index[(broken["unit_id"] == unit) & (broken["cycle"] == cutoff)]
        reference = features.transform(broken).loc[row, recomputed.columns]
        if fault == "noise":
            continue  # the batch draws differ from a per-cutoff draw; checked on the others
        np.testing.assert_allclose(
            recomputed.iloc[position].to_numpy(),
            reference.iloc[0].to_numpy(),
            rtol=1e-9,
            atol=1e-9,
        )
    identity = faulty_feature_columns(
        clean[:, :, columns], clean[:, :, columns], cycles, names, clean_table, config
    )
    np.testing.assert_allclose(
        identity.to_numpy(), clean_table[identity.columns].to_numpy(), rtol=1e-9, atol=1e-9
    )


def test_frozen_sensor_check_fires_after_ten_identical_values() -> None:
    windows = np.random.default_rng(0).normal(size=(4, 30, 2))
    windows[0, -10:, 0] = 5.0  # exactly 10 repeats
    windows[1, -9:, 0] = 5.0  # 9 repeats
    windows[2, -15:, 1] = 7.0
    real = np.full(4, 30)
    flags = repeat_flags(windows, real)
    assert flags[:, 0].tolist() == [True, False, False, False]
    assert flags[:, 1].tolist() == [False, False, True, False]
    assert not repeat_flags(windows, np.array([30, 30, 30, 9])).any(axis=1)[3]
    padded = np.full((1, 30, 2), 3.0)  # a window made of one real observation
    assert not repeat_flags(padded, np.array([1])).any()


def test_zero_and_range_checks_on_known_windows() -> None:
    rng = np.random.default_rng(1)
    fitting = rng.normal(50, 1, size=(500, 2))
    train_windows = rng.normal(50, 1, size=(200, 30, 2))
    rules = SensorRules.fit(["a", "b"], fitting, train_windows, np.full(200, 30))
    assert rules.repeat_enabled.all()
    clean = rng.normal(50, 1, size=(3, 30, 2)).clip(fitting.min(0) + 0.01, fitting.max(0) - 0.01)
    assert not rules.flags(clean, np.full(3, 30))["any"].any()
    zero = clean.copy()
    zero[1, 7, 1] = 0.0
    out = rules.flags(zero, np.full(3, 30))
    assert out["zero"].tolist() == [False, True, False] and out["range"].tolist() == [
        False,
        True,
        False,
    ]
    high = clean.copy()
    high[2, -1, 0] = fitting[:, 0].max() + 1.0
    flagged = rules.flags(high, np.full(3, 30))
    assert flagged["range"].tolist() == [False, False, True]
    assert flagged["zero"].tolist() == [False, False, False]
    frozen = clean.copy()
    frozen[0, -12:, 0] = 50.0
    assert rules.flags(frozen, np.full(3, 30))["repeat"].tolist() == [True, False, False]


def test_repeat_check_is_disabled_for_sensors_that_repeat_in_clean_data() -> None:
    rng = np.random.default_rng(2)
    windows = rng.normal(size=(300, 30, 2))
    windows[:, :, 1] = 4.2  # a near-constant sensor repeats in every window
    rules = SensorRules.fit(["a", "b"], windows.reshape(-1, 2), windows, np.full(300, 30))
    assert rules.repeat_enabled.tolist() == [True, False]
    assert not rules.flags(windows, np.full(300, 30))["repeat"].any()
