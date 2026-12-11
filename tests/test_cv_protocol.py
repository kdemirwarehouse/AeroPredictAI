import dataclasses

import numpy as np
import pandas as pd
import pytest

from aeropredict.config import ProtocolConfig, load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.data.splitting import multi_cutoff_endpoints, repeated_group_folds
from aeropredict.evaluation.cross_validation import (
    error_by_rul_band,
    evaluate_fold,
    protocol_folds,
    summarize,
)
from aeropredict.features.engineering import EngineFeatures


@pytest.fixture
def fleet() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, 41):
        life = int(rng.integers(130, 300))
        for cycle in range(1, life + 1):
            rows.append((unit, cycle, 0, 0, 100, unit + 0.1 * cycle, *rng.normal(size=20)))
    return pd.DataFrame(rows, columns=COLUMNS)


def test_folds_are_disjoint_and_cover_each_engine_once_per_repeat(fleet: pd.DataFrame) -> None:
    folds = list(repeated_group_folds(fleet, n_folds=5, n_repeats=3, seed=42))
    assert len(folds) == 15
    engines = set(fleet["unit_id"])
    for _, _, fitting, validation in folds:
        assert set(fitting).isdisjoint(validation)
        assert set(fitting) | set(validation) == engines
    for repeat in range(3):
        validated = np.concatenate([v for r, _, _, v in folds if r == repeat])
        assert sorted(validated) == sorted(engines)
    assert [tuple(v) for _, _, _, v in folds] == [
        tuple(v) for _, _, _, v in repeated_group_folds(fleet, 5, 3, 42)
    ]
    first = {tuple(v) for r, _, _, v in folds if r == 0}
    second = {tuple(v) for r, _, _, v in folds if r == 1}
    assert first != second


def test_cutoffs_cover_the_rul_range_without_test_labels(fleet: pd.DataFrame) -> None:
    labelled = add_training_rul(fleet, 125)
    endpoints = multi_cutoff_endpoints(labelled, 5, (5, 200), seed=42)
    assert endpoints["rul"].between(5, 200).all()
    pd.testing.assert_series_equal(
        endpoints["rul"], labelled.loc[endpoints.index, "rul_linear"], check_names=False
    )
    assert endpoints.groupby("unit_id").size().eq(5).all()
    assert endpoints.duplicated(["unit_id", "cycle"]).sum() == 0
    assert endpoints["rul"].min() < 40  # short RUL is represented, unlike Day 1 validation
    pd.testing.assert_frame_equal(endpoints, multi_cutoff_endpoints(labelled, 5, (5, 200), 42))
    assert not endpoints.equals(multi_cutoff_endpoints(labelled, 5, (5, 200), 42, repeat=1))


def test_cutoffs_do_not_depend_on_fold_composition(fleet: pd.DataFrame) -> None:
    subset = fleet.loc[fleet["unit_id"].isin([3, 7, 11])]
    full = multi_cutoff_endpoints(fleet, 5, (5, 200), 42)
    partial = multi_cutoff_endpoints(subset, 5, (5, 200), 42)
    pd.testing.assert_frame_equal(full.loc[full["unit_id"].isin([3, 7, 11])], partial)


def test_short_engine_keeps_every_admissible_cycle() -> None:
    frame = pd.DataFrame({"unit_id": 1, "cycle": range(1, 11)})
    endpoints = multi_cutoff_endpoints(frame, 5, (2, 200), seed=1)
    assert len(endpoints) == 5 and endpoints["cycle"].is_unique
    tiny = multi_cutoff_endpoints(frame, 5, (5, 200), seed=1)
    assert sorted(tiny["rul"]) == [5, 6, 7, 8, 9]


def test_fold_features_use_only_past_and_fitting_engines(fleet: pd.DataFrame) -> None:
    config = load_training_config()
    _, _, fitting_ids, validation_ids = next(repeated_group_folds(fleet, 5, 1, 42))
    fitting = fleet.loc[fleet["unit_id"].isin(fitting_ids)]
    validation = fleet.loc[fleet["unit_id"].isin(validation_ids)]
    generator = EngineFeatures(config, "temporal").fit(fitting)
    features = generator.transform(validation)
    cut = multi_cutoff_endpoints(add_training_rul(validation, 125), 3, (5, 200), 42)
    for index, row in cut.iterrows():
        prefix = validation.loc[
            validation["unit_id"].eq(row["unit_id"]) & validation["cycle"].le(row["cycle"])
        ]
        pd.testing.assert_series_equal(generator.transform(prefix).loc[index], features.loc[index])
    # Changing validation observations leaves the fitted sensor selection unchanged.
    altered = validation.assign(sensor_2=1e6)
    assert EngineFeatures(config, "temporal").fit(fitting).sensors_ == generator.sensors_
    assert generator.transform(altered).shape == features.shape


def test_protocol_folds_and_fold_scoring(fleet: pd.DataFrame) -> None:
    config = dataclasses.replace(
        load_training_config(),
        random_forest={"n_estimators": 5, "max_depth": 3},
        xgboost={"n_estimators": 5, "max_depth": 2},
    )
    config = dataclasses.replace(
        config, protocol=dataclasses.replace(config.protocol, n_folds=4, n_repeats=1)
    )
    labelled = add_training_rul(fleet, config.rul_cap)
    folds = list(protocol_folds(labelled, config))
    assert len(folds) == 4
    for fold in folds:
        assert set(fold.fitting["unit_id"]).isdisjoint(fold.validation["unit_id"])
        assert set(fold.endpoints["unit_id"]) <= set(fold.validation["unit_id"])
    predictions, metrics = evaluate_fold(folds[0], config)
    assert len(metrics) == 16
    assert {"unit_id", "fold", "repeat", "cutoff_cycle", "true_rul", "model"} <= set(predictions)
    assert predictions["predicted_rul"].ge(0).all()
    assert len(summarize(metrics)) == 16 and len(error_by_rul_band(predictions)) > 0

    holdout = dataclasses.replace(config.protocol, name="day1_holdout")
    (single,) = protocol_folds(labelled, dataclasses.replace(config, protocol=holdout))
    assert single.endpoints["unit_id"].is_unique


def test_protocol_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="Unknown protocol"):
        ProtocolConfig(name="nope")
    with pytest.raises(ValueError, match="n_folds"):
        ProtocolConfig(n_folds=1)
