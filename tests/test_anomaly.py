import builtins
import inspect
import sys

import numpy as np
import pytest

from aeropredict.anomaly import detectors as detectors_module
from aeropredict.anomaly.detectors import (
    AutoencoderDetector,
    IsolationForestDetector,
    available_detectors,
    make_detector,
    torch_available,
)
from aeropredict.anomaly.features import flatten_windows, window_summary
from aeropredict.anomaly.health import (
    ScoreReference,
    engine_trajectory_metrics,
    first_run_start,
    fit_health_detector,
    fit_ood_detector,
)
from aeropredict.config import load_training_config
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.deep.windows import WindowBuilder
from aeropredict.evaluation import anomaly as anomaly_module
from aeropredict.evaluation.anomaly import engine_ratio_interval, repeat_zero_folds


class Recorder:
    """A detector double that remembers what it was fitted on."""

    name = "recorder"

    def __init__(self) -> None:
        self.fitted_on: np.ndarray | None = None

    def fit(self, windows):
        self.fitted_on = np.asarray(windows)
        return self

    def score(self, windows):
        return np.asarray(windows, dtype=float).mean(axis=(1, 2))


def windows_of(rng, n: int, shift: float = 0.0, steps: int = 8, sensors: int = 3):
    return rng.normal(size=(n, steps, sensors)).astype(np.float32) + shift


def test_window_summary_statistics() -> None:
    ramp = np.tile(np.arange(5.0)[None, :, None], (2, 1, 2)) * np.array([1.0, 2.0])
    summary = window_summary(ramp)
    assert summary.shape == (2, 8)
    np.testing.assert_allclose(
        summary[0], [4, 8, 2, 4, 1, 2, np.std(np.arange(5)), 2 * np.std(np.arange(5))]
    )
    assert flatten_windows(ramp).shape == (2, 10)


def test_health_detector_is_fitted_on_the_first_30_cycles_only() -> None:
    rng = np.random.default_rng(0)
    windows = windows_of(rng, 100)
    cycles = np.tile(np.arange(1, 51), 2)
    recorder = Recorder()
    fitted = fit_health_detector(recorder, windows, cycles)
    assert recorder.fitted_on.shape[0] == 60  # 30 cycles of each of two engines
    np.testing.assert_array_equal(recorder.fitted_on, windows[cycles <= 30])
    # The threshold is the 99th percentile of the healthy scores only.
    expected = np.percentile(windows[cycles <= 30].mean(axis=(1, 2)), 99)
    assert fitted.reference.threshold == pytest.approx(expected)
    # The OOD variant, by contrast, sees every window.
    every = Recorder()
    fit_ood_detector(
        every,
        windows,
    )
    assert every.fitted_on.shape[0] == 100


def test_threshold_ignores_validation_and_other_subsets(fleet) -> None:
    config = load_training_config()
    train = add_training_rul(fleet(units=10, seed=1), config.rul_cap)
    fold = next(repeat_zero_folds(train, config))
    builder = WindowBuilder(config).fit(fold.fitting)
    fit_windows = builder.transform(fold.fitting)[0]
    cycles = fold.fitting["cycle"].to_numpy()
    first = fit_health_detector(IsolationForestDetector(n_estimators=20), fit_windows, cycles)
    # Wrecking the validation engines and building a far-away "FD003/FD002" frame changes nothing.
    sensors = [c for c in fold.validation.columns if c.startswith("sensor_")]
    wrecked = fold.validation.copy()
    wrecked[sensors] = wrecked[sensors] * 50 + 100
    builder.transform(wrecked)
    far = fleet(units=4, seed=9)
    far[sensors] = far[sensors] * 30 + 500
    builder.transform(far)
    again = fit_health_detector(IsolationForestDetector(n_estimators=20), fit_windows, cycles)
    assert first.reference.threshold == again.reference.threshold
    # Fitting functions take only fitting windows: no validation or other-subset argument exists.
    for function in (fit_health_detector, fit_ood_detector):
        names = set(inspect.signature(function).parameters)
        assert not names & {"validation", "target", "far", "test"}
    source = inspect.getsource(anomaly_module)
    assert "load_terminal_labels" not in source and "terminal_observations" not in source
    # The builder's scaling comes from fitting engines; the frames it later transforms do not move it.
    state = builder.state()
    assert state["mean"] == WindowBuilder(config).fit(fold.fitting).state()["mean"]


def test_unlike_input_scores_higher_for_both_detectors() -> None:
    rng = np.random.default_rng(1)
    train = windows_of(rng, 400, steps=30, sensors=5)
    same = windows_of(rng, 200, steps=30, sensors=5)
    unlike = windows_of(rng, 200, shift=4.0, steps=30, sensors=5)
    names = ["isolation_forest"] + (["autoencoder"] if torch_available() else [])
    for name in names:
        detector = AutoencoderDetector(epochs=5) if name == "autoencoder" else make_detector(name)
        fitted = fit_ood_detector(detector, train)
        low, high = fitted.score(same), fitted.score(unlike)
        assert high.mean() > low.mean()
        assert fitted.reference.exceeds(high).mean() > 0.9
        assert fitted.reference.exceeds(low).mean() < 0.2
        assert fitted.reference.percentile(high).mean() > fitted.reference.percentile(low).mean()


def test_isolation_forest_runs_without_torch(monkeypatch) -> None:
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch is blocked for this test")
        return real_import(name, *args, **kwargs)

    for key in [k for k in sys.modules if k == "torch" or k.startswith("torch.")]:
        monkeypatch.delitem(sys.modules, key)
    monkeypatch.setattr(builtins, "__import__", blocked)
    monkeypatch.setattr(detectors_module.importlib.util, "find_spec", lambda name: None)
    assert available_detectors() == ("isolation_forest",)
    rng = np.random.default_rng(2)
    fitted = fit_health_detector(
        make_detector("isolation_forest"),
        windows_of(rng, 120, steps=10),
        np.tile(np.arange(1, 41), 3),
    )
    scores = fitted.score(windows_of(rng, 10, steps=10))
    assert scores.shape == (10,) and np.isfinite(scores).all()
    with pytest.raises(ImportError):
        AutoencoderDetector(epochs=1).fit(windows_of(rng, 20, steps=10))


def test_autoencoder_is_seeded_and_scores_reconstruction_error() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    data = windows_of(rng, 64, steps=6, sensors=2)
    first = AutoencoderDetector(epochs=3, seed=7).fit(data).score(data)
    second = AutoencoderDetector(epochs=3, seed=7).fit(data).score(data)
    np.testing.assert_allclose(first, second)
    assert (first >= 0).all()
    network = AutoencoderDetector(epochs=1).fit(data).network_
    assert [layer.out_features for layer in network if hasattr(layer, "out_features")] == [
        64,
        8,
        64,
        12,
    ]


def test_score_reference_percentile_and_alarm() -> None:
    reference = ScoreReference.from_scores(np.arange(1.0, 101.0))
    assert reference.threshold == pytest.approx(99.01)
    np.testing.assert_allclose(reference.percentile(np.array([0.0, 50.0, 1000.0])), [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(reference.exceeds(np.array([99.0, 100.0])), [False, True])


def test_trajectory_metrics_lead_time_and_sustained_alarm() -> None:
    cycle = np.arange(1, 11)
    rul = 10 - cycle
    alarm = np.array(
        [
            0,
            0,
            1,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
        ],
        dtype=bool,
    )
    health = np.linspace(0, 1, 10)
    result = engine_trajectory_metrics(cycle, rul, health, alarm)
    assert result["lead_time"] == 7.0  # first alarm at cycle 3, failure after cycle 10
    assert result["sustained_lead_time"] is None  # only 4 consecutive alarms at the end
    assert result["monotonicity"] == pytest.approx(1.0)
    assert result["first_alarm_false"] is False
    assert first_run_start(np.array([0, 1, 1, 0, 1, 1, 1], dtype=bool), 3) == 4
    quiet = engine_trajectory_metrics(cycle, rul, health, np.zeros(10, dtype=bool))
    assert quiet["alarmed"] is False and quiet["lead_time"] is None


def test_engine_bootstrap_interval_brackets_the_mean() -> None:
    units = np.repeat(np.arange(20), 5)
    flags = (units % 4 == 0).astype(float)
    low, high = engine_ratio_interval(units, flags, resamples=500)
    assert low <= flags.mean() <= high
    assert engine_ratio_interval(units, np.zeros(100), resamples=50) == (0.0, 0.0)
