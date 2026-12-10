"""Construct estimators and persist a fitted raw-observation prediction pipeline."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from aeropredict.config import TrainingConfig
from aeropredict.features.engineering import EngineFeatures

MODEL_NAMES = ("dummy", "linear_regression", "random_forest", "xgboost")


def make_regressor(name: str, config: TrainingConfig) -> Pipeline:
    """Give every baseline the same training-only median imputation and scaling."""
    estimators = {
        "dummy": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            random_state=config.seed, n_jobs=4, **config.random_forest
        ),
        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=config.seed,
            n_jobs=4,
            **config.xgboost,
        ),
    }
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("regressor", estimators[name]),
        ]
    )


def predict_nonnegative(pipeline: Pipeline, features: pd.DataFrame) -> NDArray[np.float64]:
    """Apply the same zero lower bound for evaluation and artifact inference."""
    return np.maximum(pipeline.predict(features), 0.0)


@dataclass
class BaselineBundle:
    """Fitted feature selector, preprocessing, estimator, and feature metadata."""

    features: EngineFeatures
    pipeline: Pipeline
    metadata: dict

    def predict(self, observations: pd.DataFrame) -> pd.Series:
        """Predict RUL per input row from complete observed prefixes for each engine."""
        estimates = predict_nonnegative(self.pipeline, self.features.transform(observations))
        return pd.Series(estimates, index=observations.index, name="predicted_rul")


def save_bundle(bundle: BaselineBundle, path: Path) -> None:
    """Publish the completed model bundle atomically on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_bundle(path: Path) -> BaselineBundle:
    """Reload a bundle produced by a trusted experiment."""
    bundle = joblib.load(path)
    if not isinstance(bundle, BaselineBundle):
        raise TypeError("Expected an AeroPredict BaselineBundle")
    return bundle
