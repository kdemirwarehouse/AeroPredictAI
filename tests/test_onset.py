"""ADR 019: onset detection, engine-specific labels, and the unchanged fixed-cap path."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from aeropredict.anomaly.onset import (
    CAP_RANGE,
    FALLBACK_CAP,
    cap_from_onset,
    caps_by_unit,
    onset_caps,
)
from aeropredict.config import load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.data.preprocessing import add_engine_capped_rul, add_training_rul
from aeropredict.evaluation.cross_validation import (
    ONSET_COLUMN,
    evaluate_fold,
    onset_fold,
    protocol_folds,
    run_cv,
)

SENSOR = "sensor_2"


def drifting_fleet(units: int = 8, seed: int = 0, lifetime: int = 160, onset: int = 90):
    """Engines whose sensors all shift steadily after ``onset`` (known degradation)."""
    rng = np.random.default_rng(seed)
    signs = np.where(np.arange(20) % 2 == 0, 1.0, -1.0)
    rows = []
    for unit in range(1, units + 1):
        for cycle in range(1, lifetime + 1):
            drift = max(0, cycle - onset) * 0.25
            noise = rng.normal(size=20) * 0.3
            noise += drift * signs
            rows.append((unit, cycle, 0, 0, 100, 5.0, *noise))
    return pd.DataFrame(rows, columns=COLUMNS)


def small_config():
    config = load_training_config()
    config = dataclasses.replace(
        config,
        xgboost={"n_estimators": 5, "max_depth": 2},
        protocol=dataclasses.replace(config.protocol, n_folds=4, n_repeats=1),
    )
    return config


def test_cap_rule_clips_to_the_range_and_falls_back() -> None:
    low, high = CAP_RANGE
    assert cap_from_onset(200, None) == FALLBACK_CAP == 125
    assert cap_from_onset(200, 190) == low  # RUL at onset 10 -> clipped up to 80
    assert cap_from_onset(400, 100) == high  # RUL at onset 300 -> clipped down to 200
    assert cap_from_onset(300, 150) == 150  # inside the range, kept as it is


def test_degrading_engines_alarm_and_caps_stay_in_range() -> None:
    config = small_config()
    caps = onset_caps(drifting_fleet(), config)
    assert caps["alarmed"].all()
    assert caps["cap"].between(*CAP_RANGE).all()
    assert (caps["onset_cycle"] > 30).all() and (caps["onset_cycle"] < 160).all()
    assert caps["lifetime"].eq(160).all()


def test_engine_without_a_sustained_alarm_gets_the_fallback_cap() -> None:
    rng = np.random.default_rng(3)
    rows = [
        (unit, cycle, 0, 0, 100, 5.0, *rng.normal(size=20) * 0.3)
        for unit in range(1, 9)
        for cycle in range(1, 121)
    ]
    frame = pd.DataFrame(rows, columns=COLUMNS)
    caps = onset_caps(frame, small_config())
    quiet = caps.loc[~caps["alarmed"]]
    assert len(quiet) > 0
    assert quiet["cap"].eq(125.0).all() and quiet["onset_cycle"].isna().all()


def test_onset_uses_only_the_fitting_engines() -> None:
    config = small_config()
    fleet = drifting_fleet(units=10)
    fitting = fleet.loc[fleet["unit_id"] <= 6]
    base = onset_caps(fitting, config)
    assert set(base["unit_id"]) == set(range(1, 7))
    # Wild values in engines that are not passed in cannot change anything: same input, same caps.
    other = fleet.loc[fleet["unit_id"] > 6].copy()
    other[SENSOR] = 1e6
    pd.testing.assert_frame_equal(base, onset_caps(fitting, config))
    both = onset_caps(pd.concat([fitting, other], ignore_index=True), config)
    assert set(both["unit_id"]) == set(range(1, 11))  # shows the function trusts its input


def test_onset_fold_labels_fitting_engines_and_leaves_validation_untouched(fleet) -> None:
    config = small_config()
    labelled = add_training_rul(fleet(units=12, seed=1), config.rul_cap)
    fold = next(protocol_folds(labelled, config))
    new, caps = onset_fold(fold, config)
    assert ONSET_COLUMN in new.fitting and ONSET_COLUMN not in new.validation
    assert set(caps["unit_id"]) == set(fold.fitting["unit_id"])
    assert set(caps["unit_id"]).isdisjoint(fold.validation["unit_id"])
    pd.testing.assert_frame_equal(new.validation, fold.validation)
    pd.testing.assert_frame_equal(new.endpoints, fold.endpoints)
    label = new.fitting[ONSET_COLUMN]
    assert (label <= new.fitting["rul_linear"]).all() and label.ge(0).all()


def test_engine_capped_rul_with_the_old_cap_equals_the_piecewise_label(fleet) -> None:
    frame = add_training_rul(fleet(units=5), 125)
    caps = {unit: 125.0 for unit in frame["unit_id"].unique()}
    capped = add_engine_capped_rul(frame, caps)
    np.testing.assert_array_equal(capped[ONSET_COLUMN].to_numpy(), frame["rul_piecewise"])
    with pytest.raises(ValueError, match="No cap"):
        add_engine_capped_rul(frame, {1: 125.0})
    with pytest.raises(ValueError, match="positive"):
        add_engine_capped_rul(frame, {**caps, 1: 0.0})


def test_engine_specific_labels_use_each_engines_own_cap(fleet) -> None:
    frame = add_training_rul(fleet(units=3), 125)
    caps = {1: 10.0, 2: 30.0, 3: 500.0}
    capped = add_engine_capped_rul(frame, caps)
    for unit, cap in caps.items():
        part = capped.loc[capped["unit_id"] == unit]
        assert part[ONSET_COLUMN].max() == min(cap, part["rul_linear"].max())


def test_fixed_label_cap_is_identical_to_the_existing_pipeline(fleet) -> None:
    config = small_config()
    labelled = add_training_rul(fleet(units=12, seed=2), config.rul_cap)
    fold = next(protocol_folds(labelled, config))
    default = evaluate_fold(fold, config, models=("linear_regression", "xgboost"))
    explicit = evaluate_fold(
        fold, config, models=("linear_regression", "xgboost"), label_cap="fixed"
    )
    for a, b in zip(default, explicit, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_onset_rows_are_named_apart_and_scored_on_uncapped_truth(fleet) -> None:
    config = small_config()
    labelled = add_training_rul(fleet(units=12, seed=4), config.rul_cap)
    fold = next(protocol_folds(labelled, config))
    onset, _ = onset_fold(fold, config)
    predictions, metrics = evaluate_fold(onset, config, models=("xgboost",), label_cap="onset")
    assert set(predictions["model"]) == {"xgboost_temporal_onset"}
    assert set(predictions["target"]) == {"onset"}
    # The truth in the output is the validation engine's linear RUL at the cutoff, never capped.
    np.testing.assert_array_equal(predictions["true_rul"].to_numpy(), fold.endpoints["rul"])
    assert predictions["predicted_rul"].ge(0).all() and len(metrics) == 1


def test_onset_option_rejects_unsupported_requests(fleet) -> None:
    config = small_config()
    with pytest.raises(ValueError, match="label_cap"):
        run_cv(None, config, ("xgboost",), label_cap="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="supports"):
        run_cv(None, config, ("random_forest",), label_cap="onset")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="normalization"):
        run_cv(None, config, ("xgboost",), "normalized", "onset")  # type: ignore[arg-type]
    labelled = add_training_rul(fleet(units=12), config.rul_cap)
    fold = next(protocol_folds(labelled, config))
    with pytest.raises(ValueError, match="onset_fold"):
        evaluate_fold(fold, config, models=("xgboost",), label_cap="onset")
    assert caps_by_unit(pd.DataFrame({"unit_id": [1], "cap": [90.0]})) == {1: 90.0}


def test_deep_regressor_default_target_is_unchanged(fleet) -> None:
    pytest.importorskip("torch")
    from aeropredict.deep.training import DeepRegressor

    config = small_config()
    config = dataclasses.replace(
        config, deep=dataclasses.replace(config.deep, max_epochs=2, num_threads=1)
    )
    labelled = add_training_rul(fleet(units=8, seed=5), config.rul_cap)
    rows = labelled.index[:10]
    default = DeepRegressor("mlp", config, 7).fit(labelled).predict(labelled, rows)
    explicit = (
        DeepRegressor("mlp", config, 7, target_column="rul_piecewise")
        .fit(labelled)
        .predict(labelled, rows)
    )
    np.testing.assert_array_equal(default, explicit)


def _synthetic_predictions(rng: np.random.Generator) -> pd.DataFrame:
    """Two candidates on identical cutoffs; the onset one is worse by a fixed bias."""
    rows = []
    for repeat in range(2):
        for fold in range(3):
            for unit in range(fold * 4, fold * 4 + 4):
                truth = rng.uniform(5, 190, size=5)
                for model, mode, target, bias in (
                    ("gru", "window", "piecewise", 0.0),
                    ("gru_onset", "window", "onset", 20.0),
                ):
                    for rul in truth:
                        rows.append((unit, fold, repeat, 10, rul, model, mode, target, rul + bias))
    columns = [
        "unit_id",
        "fold",
        "repeat",
        "cutoff_cycle",
        "true_rul",
        "model",
        "feature_mode",
        "target",
        "predicted_rul",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_cap_summary_counts_clipped_and_unalarmed_engines() -> None:
    from aeropredict.evaluation.onset_report import summarize_caps

    caps = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "lifetime": [150, 200, 250, 300],
            "onset_cycle": [140, 120, 10, np.nan],
            "onset_rul": [10, 80, 240, np.nan],
            "cap": [80.0, 80.0, 200.0, 125.0],
            "alarmed": [True, True, True, False],
            "clipped": [True, False, True, False],
            "repeat": 0,
            "fold": 0,
        }
    )
    summary = summarize_caps(caps)
    assert summary["never_alarmed"] == 1
    assert summary["clipped_low"] == 1 and summary["clipped_high"] == 1
    assert summary["cap_equal_125"] == 1 and summary["cap_above_125"] == 1


def test_family_comparison_is_paired_and_signed_onset_minus_fixed() -> None:
    from aeropredict.evaluation.onset_report import FAMILIES, compare_family

    predictions = _synthetic_predictions(np.random.default_rng(0))
    config = small_config()
    fixed_key, onset_key = FAMILIES["GRU"]
    result = compare_family(predictions, fixed_key, onset_key, config.protocol, config.seed)
    main = result["main"]
    assert main["rmse_fixed"] == pytest.approx(0.0, abs=1e-9)
    assert main["rmse_onset"] == pytest.approx(20.0)
    assert main["diff"] == pytest.approx(20.0)
    assert main["ci_low"] <= main["diff"] <= main["ci_high"]
    assert result["bands"]["150+"]["bias_onset"] == pytest.approx(20.0)
