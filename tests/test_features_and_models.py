from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aeropredict.config import load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.data.splitting import split_engines, validation_endpoints
from aeropredict.evaluation.metrics import phm_score, regression_metrics
from aeropredict.features.engineering import EngineFeatures
from aeropredict.models.baseline import BaselineBundle, load_bundle, make_regressor, save_bundle


@pytest.fixture
def observations() -> pd.DataFrame:
    values = [
        (unit, cycle, 0, 0, 100, unit * 100 + 2 * cycle, *([1.0] * 20))
        for unit in range(1, 7)
        for cycle in range(1, 21)
    ]
    return pd.DataFrame(values, columns=COLUMNS)


def test_temporal_features_reset_by_engine_and_use_only_the_prefix(
    observations: pd.DataFrame,
) -> None:
    generator = EngineFeatures(load_training_config(), "temporal").fit(observations)
    features = generator.transform(observations.sample(frac=1, random_state=9)).sort_index()
    assert generator.sensors_ == ["sensor_1"]
    assert features.loc[4, "sensor_1__lag_1"] == 108
    assert features.loc[4, "sensor_1__diff_1"] == 2
    assert features.loc[4, "sensor_1__mean_5"] == 106
    assert features.loc[4, "sensor_1__std_5"] == pytest.approx(np.sqrt(8))
    assert features.loc[4, "sensor_1__min_5"] == 102
    assert features.loc[4, "sensor_1__max_5"] == 110
    assert features.loc[4, "sensor_1__slope_5"] == pytest.approx(2)
    assert features.loc[20, "sensor_1__ema_10"] == 202
    assert np.isnan(features.loc[20, "sensor_1__lag_1"])
    assert np.isnan(features.loc[20, "sensor_1__mean_5"])
    prefix = observations.loc[observations["cycle"].le(8)]
    pd.testing.assert_frame_equal(generator.transform(prefix), features.loc[prefix.index])


def test_split_selection_and_preprocessing_are_training_only(observations: pd.DataFrame) -> None:
    config = load_training_config()
    fitting, validation = split_engines(observations, 0.33, config.seed)
    assert set(fitting["unit_id"]).isdisjoint(validation["unit_id"])
    assert len(fitting) + len(validation) == len(observations)
    pd.testing.assert_frame_equal(fitting, split_engines(observations, 0.33, config.seed)[0])
    endpoints = validation_endpoints(validation, config.validation_cutoff_fractions, config.seed)
    assert endpoints["unit_id"].is_unique
    assert endpoints["cycle"].between(7, 14).all()

    generator = EngineFeatures(config, "snapshot").fit(fitting)
    training_features = generator.transform(fitting)
    model = make_regressor("linear_regression", config).fit(training_features, fitting["cycle"])
    validation["sensor_2"] = validation["cycle"] * 50
    validation["sensor_1"] = 1_000_000.0
    model.predict(generator.transform(validation))
    assert "sensor_2" not in training_features
    assert model["scaler"].mean_[-1] == fitting["sensor_1"].mean()
    assert model["imputer"].statistics_[-1] == fitting["sensor_1"].median()


def test_metrics_are_asymmetric() -> None:
    assert phm_score([50], [60]) == pytest.approx(np.expm1(1))
    assert phm_score([50], [40]) == pytest.approx(np.expm1(10 / 13))
    assert regression_metrics([10, 20], [10, 20]) == {"mae": 0, "rmse": 0, "r2": 1, "phm_score": 0}
    with pytest.raises(ValueError, match="matching"):
        phm_score([10, 20], [10])


def test_serialization_round_trip(tmp_path: Path, observations: pd.DataFrame) -> None:
    config = load_training_config()
    generator = EngineFeatures(config, "temporal").fit(observations)
    training = generator.transform(observations)
    pipeline = make_regressor("linear_regression", config).fit(training, observations["cycle"])
    bundle = BaselineBundle(generator, pipeline, {"columns": training.columns.tolist()})
    path = tmp_path / "model.joblib"
    save_bundle(bundle, path)
    reopened = load_bundle(path)
    pd.testing.assert_series_equal(reopened.predict(observations), bundle.predict(observations))
    assert reopened.metadata == bundle.metadata
