import numpy as np
import pandas as pd

from aeropredict.robustness.analysis import (
    Bootstrap,
    detection_overview,
    scenario_rows,
    silent_lists,
)
from aeropredict.robustness.experiment import Pooled, sensor_sets, top_pairs

N = 60


def pooled(shift: float, warn_if: float, warn_ae: float, rules: float, seed: int = 0) -> Pooled:
    rng = np.random.default_rng(seed)
    rul = np.linspace(10, 140, N)
    prediction = rul + rng.normal(0, 3, N) + shift
    return Pooled(
        unit=np.repeat(np.arange(N // 3), 3),
        rul=rul,
        cycle=np.arange(N) + 20,
        fold=np.repeat(np.arange(3), N // 3),
        prediction={"m": prediction},
        lower={"m": np.maximum(prediction - 15, 0)},
        upper={"m": prediction + 15},
        warning={
            "isolation_forest": rng.random(N) < warn_if,
            "autoencoder": rng.random(N) < warn_ae,
        },
        rules={
            "any": rng.random(N) < rules,
            "repeat": np.zeros(N, bool),
            "zero": np.zeros(N, bool),
            "range": np.zeros(N, bool),
        },
    )


def test_late_unwarned_fault_is_flagged_silent_dangerous() -> None:
    clean = pooled(0.0, 0.0, 0.0, 0.0)
    scenarios = {
        ("freeze", ("a",)): pooled(15.0, 0.1, 0.2, 0.0, seed=1),  # late and quiet
        ("zero", ("a",)): pooled(15.0, 1.0, 1.0, 1.0, seed=2),  # late but noticed
        ("noise", ("a",)): pooled(-20.0, 0.0, 0.0, 0.0, seed=3),  # early (safe side), quiet
        ("drift", ("a",)): pooled(5.0, 0.0, 0.0, 0.0, seed=4),  # late by less than 10
    }
    rows = scenario_rows(clean, scenarios, ["m"])
    silent = rows.set_index("fault")["silent_dangerous"]
    assert silent.to_dict() == {"freeze": True, "zero": False, "noise": False, "drift": False}
    freeze = rows[rows["fault"] == "freeze"].iloc[0]
    assert 13 < freeze["bias_shift"] < 17
    assert freeze["bias_shift_lo"] < freeze["bias_shift"] < freeze["bias_shift_hi"]
    assert freeze["rmse_increase"] > 10
    assert freeze["warn_any"] >= max(freeze["warn_if"], freeze["warn_ae"])
    assert 0.0 <= freeze["coverage90_fault"] <= freeze["coverage90_clean"] + 0.01
    lists = silent_lists(rows)
    assert lists["silent_dangerous"]["count"] == 1
    assert lists["silent_dangerous"]["items"][0]["fault"] == "freeze"


def test_rules_can_rescue_a_silent_fault() -> None:
    clean = pooled(0.0, 0.0, 0.0, 0.0)
    rows = scenario_rows(clean, {("freeze", ("a",)): pooled(15.0, 0.0, 0.0, 1.0, seed=5)}, ["m"])
    assert bool(rows["silent_dangerous"].iloc[0]) and not bool(rows["silent_after_rules"].iloc[0])


def test_detection_overview_splits_rules_and_detectors() -> None:
    clean = pooled(0.0, 0.0, 0.0, 0.0)
    scenarios = {("freeze", ("a",)): pooled(10.0, 1.0, 0.0, 0.0, seed=6)}
    rows = scenario_rows(clean, scenarios, ["m"])
    overview = detection_overview(rows, scenarios)["freeze"]
    split = overview["rules_vs_detectors"]
    assert split["detectors_only"] == 1.0 and split["both"] == 0.0 and split["neither"] == 0.0
    assert overview["single"]["warn_any"] == 1.0


def test_paired_bootstrap_interval_contains_the_point_estimate() -> None:
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(40), 5)
    clean = rng.normal(0, 4, len(units))
    faulty = clean + 6.0
    boot = Bootstrap(units, resamples=300)
    low, high = boot.bias_shift(clean, faulty)
    assert low == high == 6.0 or low < 6.0 < high or abs(low - 6.0) < 1e-9
    low, high = boot.rmse_increase(clean, faulty)
    assert low < high


def test_sensor_sets_and_top_pairs() -> None:
    table = pd.DataFrame({"sensor": ["s4", "s2", "s21", "s7"], "rmse_increase": [3, 2, 1, 0]})
    assert top_pairs(table) == [("s4", "s2"), ("s4", "s21"), ("s2", "s21")]
    assert sensor_sets(["s2", "s4"], [("s2", "s4")]) == [("s2",), ("s4",), ("s2", "s4")]


def test_compute_rule_skips_models_after_the_first_gru_fold(monkeypatch) -> None:
    from types import SimpleNamespace

    from aeropredict.robustness import experiment

    trained: list[tuple[str, int]] = []

    def fake_load(name, ctx, config, cache):
        trained.append((name, ctx.fold.fold))
        return {"regressor": name, "pipeline": name, "seconds": 600.0, "cached": False}

    class Context(SimpleNamespace):
        def predict(self, name, raw, mask):
            return np.zeros(1)

    monkeypatch.setattr(experiment, "load_or_fit", fake_load)
    contexts = [
        Context(fold=SimpleNamespace(fold=i), models={}, clean={}, raw=None, mask=None)
        for i in range(5)
    ]
    ran, report = experiment.attach_models(
        contexts, None, None, ["xgboost", "gru", "lstm", "mlp"], 60.0, progress=lambda m: None
    )
    assert ran == ["xgboost", "gru"]
    assert {name for name, _ in trained} == {"xgboost", "gru"}
    assert set(report["skipped"]) == {"lstm", "mlp"} and report["projection_minutes"] > 60
    assert all("lstm" not in ctx.models and "mlp" not in ctx.models for ctx in contexts)
