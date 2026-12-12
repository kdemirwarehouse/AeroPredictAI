import builtins
import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aeropredict.config import DataConfig, load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.evaluation import transfer as transfer_module
from aeropredict.evaluation.cross_validation import evaluate_fold, protocol_folds
from aeropredict.evaluation.transfer import (
    baseline_predictor,
    infer_failure_clusters,
    load_training_frame,
    sensor_shift_report,
    transfer_predictions,
)
from aeropredict.evaluation.transfer_card import aligned_pair, build_transfer_card, paired_penalty
from aeropredict.features.engineering import EngineFeatures


def small_config(units_per_fold: int = 4):
    config = load_training_config()
    protocol = dataclasses.replace(config.protocol, n_folds=5, n_repeats=2, bootstrap_resamples=200)
    return dataclasses.replace(config, protocol=protocol)


def shifted_fleet(fleet, units: int, seed: int, shift: float, scale: float) -> pd.DataFrame:
    """A fleet with a downward trend whose mean and spread differ per subset."""
    frame = fleet(units=units, seed=seed)
    sensors = [c for c in COLUMNS if c.startswith("sensor_")]
    frame[sensors] = frame[sensors] * scale + shift
    frame["sensor_2"] = frame["sensor_2"] - 0.05 * frame["cycle"]
    return frame


def test_transfer_does_not_refit_sensors_or_scaling_on_the_target(fleet) -> None:
    config = small_config()
    source = add_training_rul(shifted_fleet(fleet, 12, 0, 0.0, 1.0), config.rul_cap)
    target = add_training_rul(shifted_fleet(fleet, 12, 1, 50.0, 7.0), config.rul_cap)
    target["sensor_3"] = 4.2  # constant in the target only; the selection must not change
    expected = EngineFeatures(config, "temporal").fit(source).sensors_
    predictor = baseline_predictor("linear_regression", source, config)
    before = list(predictor.state["sensors"])
    predictor.predict(target)
    assert before == expected == predictor.state["sensors"]
    assert "sensor_3" in expected  # kept although it is constant in the target
    # The prediction on the target equals what the source-fitted generator yields, never a refit.
    first = predictor.predict(target)
    again = predictor.predict(target)
    pd.testing.assert_series_equal(first, again)


def test_deep_transfer_keeps_source_scaling(fleet) -> None:
    pytest.importorskip("torch")
    from aeropredict.deep.training import DeepRegressor

    config = small_config()
    config = dataclasses.replace(config, deep=dataclasses.replace(config.deep, window=8))
    source = add_training_rul(shifted_fleet(fleet, 8, 0, 0.0, 1.0), config.rul_cap)
    target = add_training_rul(shifted_fleet(fleet, 8, 1, 50.0, 7.0), config.rul_cap)
    model = DeepRegressor("gru", config, 1).fit(source, epochs=1)
    state = model.builder_.state()
    model.predict(target)
    assert model.builder_.state() == state
    assert np.allclose(state["mean"], source[state["sensors"]].mean().to_numpy(), atol=1e-6)
    assert not np.allclose(state["mean"], target[state["sensors"]].mean().to_numpy(), atol=1.0)


def test_transfer_and_in_domain_use_identical_cutoffs(fleet) -> None:
    config = small_config()
    source = add_training_rul(fleet(units=10, seed=0), config.rul_cap)
    target = add_training_rul(fleet(units=20, seed=3), config.rul_cap)
    predictor = baseline_predictor("linear_regression", source, config)
    transfer = transfer_predictions(target, config, {"linear_regression": predictor})
    in_domain = pd.concat(
        [
            evaluate_fold(fold, config, models=("linear_regression",))[0]
            for fold in protocol_folds(target, config)
        ]
    )
    in_domain = in_domain[
        (in_domain["feature_mode"] == "temporal") & (in_domain["target"] == "piecewise")
    ]
    left, right = aligned_pair(transfer, in_domain)
    assert len(left) == len(right) == len(transfer) and len(transfer) > 0
    key = ["repeat", "fold", "unit_id", "cutoff_cycle", "true_rul"]
    assert (
        transfer.sort_values(key)[key]
        .reset_index(drop=True)
        .equals(in_domain.sort_values(key)[key].reset_index(drop=True))
    )
    card = build_transfer_card(
        transfer, in_domain, ["linear_regression"], config.protocol, 42, "SRC", "TGT"
    )
    row = card["families"]["linear_regression"]
    assert row["penalty_ci_low"] <= row["penalty"] <= row["penalty_ci_high"]
    assert row["cutoffs"] == int((transfer["true_rul"] <= 150).sum())


def test_different_cutoffs_are_rejected() -> None:
    base = pd.DataFrame(
        {
            "repeat": 0,
            "fold": 0,
            "unit_id": [1, 2],
            "cutoff_cycle": [5, 6],
            "true_rul": [9, 8],
            "predicted_rul": [1.0, 2.0],
        }
    )
    other = base.assign(cutoff_cycle=[5, 7])
    with pytest.raises(ValueError, match="different cutoffs"):
        aligned_pair(base, other)


def test_paired_penalty_is_zero_for_identical_models_and_positive_for_a_worse_one() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"unit_id": np.repeat(np.arange(30), 4), "true_rul": rng.uniform(5, 150, 120)}
    )
    frame["predicted_rul"] = frame["true_rul"] + rng.normal(0, 5, 120)
    same = paired_penalty(frame, frame, 200, 1)
    assert same["penalty"] == 0 and same["penalty_ci_low"] == 0 == same["penalty_ci_high"]
    worse = frame.assign(predicted_rul=frame["true_rul"] + rng.normal(0, 25, 120))
    assert paired_penalty(worse, frame, 200, 1)["penalty_ci_low"] > 0


def test_sensor_report_flags_constant_and_shifted_sensors(fleet) -> None:
    source = fleet(units=10, seed=0)
    target = shifted_fleet(fleet, 10, 1, 0.0, 1.0)
    target["sensor_3"] = 1.0
    target["sensor_4"] = target["sensor_4"] + 5.0
    report = sensor_shift_report(source, target, ["sensor_2", "sensor_3", "sensor_4"]).set_index(
        "sensor"
    )
    assert "constant_in_target" in report.loc["sensor_3", "flags"]
    assert "mean_shifted" in report.loc["sensor_4", "flags"]
    assert report.loc["sensor_6", "flags"] == ""  # not used by the models, so never flagged


def test_clusters_are_labelled_by_size_and_reproducible(fleet) -> None:
    target = fleet(units=20, seed=2)
    target.loc[target["unit_id"] <= 6, "sensor_2"] += 0.3 * target["cycle"]  # a distinct group
    sensors = ["sensor_2", "sensor_3", "sensor_4"]
    first, description = infer_failure_clusters(target, sensors, window=15)
    second, _ = infer_failure_clusters(target, sensors, window=15)
    pd.testing.assert_frame_equal(first, second)
    assert set(first["cluster"]) == {"A", "B"}
    assert description["sizes"]["A"] >= description["sizes"]["B"]
    assert "not fault types" in description["label"]


def test_the_target_test_and_label_files_are_never_opened(fleet, tmp_path, monkeypatch) -> None:
    config = small_config()
    raw = tmp_path / "raw"
    raw.mkdir()
    frame = fleet(units=100, seed=5)
    frame.to_csv(raw / "train_FD003.txt", sep=" ", header=False, index=False)
    for name in ("test_FD003.txt", "RUL_FD003.txt"):
        (raw / name).write_text("this file must never be read")
    data = DataConfig("FD003", raw, tmp_path, tmp_path, tmp_path, (), "")
    opened: list[str] = []
    real_open = builtins.open

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(
        Path, "open", lambda self, *a, **k: (opened.append(str(self)), real_open(self, *a, **k))[1]
    )
    loaded = load_training_frame(data, config)
    monkeypatch.undo()
    assert loaded["unit_id"].nunique() == 100
    assert any("train_FD003" in name for name in opened)
    assert not any(("test_FD003" in n) or ("RUL_FD003" in n) for n in opened)
    source = inspect.getsource(transfer_module)
    for forbidden in (
        "load_terminal_labels",
        "terminal_observations",
        "raw_paths(data.raw_dir, data.subset)[1]",
    ):
        assert forbidden not in source
    script = Path(__file__).parents[1] / "scripts" / "evaluate_transfer.py"
    assert "load_terminal_labels" not in script.read_text(encoding="utf-8")
