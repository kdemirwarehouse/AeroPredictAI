"""Run the predeclared FD001 experiments and score frozen candidates on NASA test."""

import logging
import platform
from dataclasses import asdict
from importlib.metadata import version
from itertools import product

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import (
    SUBSETS,
    load_observations,
    load_terminal_labels,
    raw_paths,
    sha256,
)
from aeropredict.data.preprocessing import (
    add_training_rul,
    attach_terminal_labels,
    terminal_observations,
)
from aeropredict.data.splitting import split_engines, validation_endpoints
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.metrics import regression_metrics
from aeropredict.features.engineering import EngineFeatures, FeatureMode
from aeropredict.models.baseline import (
    MODEL_NAMES,
    BaselineBundle,
    load_bundle,
    make_regressor,
    predict_nonnegative,
    save_bundle,
)
from aeropredict.utils.logger import write_json

LOGGER = logging.getLogger(__name__)
MODES = ("snapshot", "temporal")
TARGETS = ("linear", "piecewise")
ORDER = ["rmse", "phm_score", "feature_mode", "target", "model"]


def _predictions(
    endpoints: pd.DataFrame, predicted: np.ndarray, model: str, feature_mode: str, target: str
) -> pd.DataFrame:
    return endpoints[["unit_id", "cycle", "rul"]].assign(
        model=model,
        feature_mode=feature_mode,
        target=target,
        predicted_rul=predicted,
        error=predicted - endpoints["rul"],
    )


def _importance(
    model: Pipeline,
    features: pd.DataFrame,
    actual: pd.Series,
    config: TrainingConfig,
    group_on: str,
) -> pd.DataFrame:
    # Shuffle all columns of a sensor or family together, preserving their joint values.
    groups: dict[str, list[str]] = {}
    for name in features:
        base, _, kind = name.partition("__")
        group = base if group_on == "sensor" else kind.split("_")[0] or "snapshot"
        groups.setdefault(group, []).append(name)
    original = regression_metrics(actual, predict_nonnegative(model, features))["rmse"]
    random = np.random.default_rng(config.seed)
    permutations = [random.permutation(len(features)) for _ in range(config.permutation_repeats)]
    results = []
    for name, columns in groups.items():
        perturbed = features.copy()
        delta = []
        for order in permutations:
            perturbed[columns] = features[columns].to_numpy()[order]
            score = regression_metrics(actual, predict_nonnegative(model, perturbed))["rmse"]
            delta.append(score - original)
        results.append({"group": name, "rmse_increase": np.mean(delta), "std": np.std(delta)})
    return pd.DataFrame(results).sort_values("rmse_increase", ascending=False)


def _validation_run(
    fitting: pd.DataFrame, validation: pd.DataFrame, endpoints: pd.DataFrame, config: TrainingConfig
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple, tuple[Pipeline, pd.DataFrame]], pd.DataFrame]:
    scores, predictions, fitted = [], [], {}
    for mode in MODES:
        generator = EngineFeatures(config, mode).fit(fitting)
        x_train = generator.transform(fitting)
        x_validation = generator.transform(validation).loc[endpoints.index]
        for target, name in product(TARGETS, MODEL_NAMES):
            model = make_regressor(name, config)
            model.fit(x_train, fitting[f"rul_{target}"])
            estimates = predict_nonnegative(model, x_validation)
            scores.append(
                {
                    "model": name,
                    "feature_mode": mode,
                    "target": target,
                    **regression_metrics(endpoints["rul"], estimates),
                }
            )
            predictions.append(_predictions(endpoints, estimates, name, mode, target))
            fitted[(name, mode, target)] = (model, x_validation)
            LOGGER.info("Finished candidate", extra={"details": scores[-1]})
    return (
        pd.DataFrame(scores).sort_values(ORDER, ignore_index=True),
        pd.concat(predictions, ignore_index=True),
        fitted,
        generator.sensor_profile_,
    )


def refit_candidates(
    train: pd.DataFrame, selected: pd.DataFrame, data: DataConfig, config: TrainingConfig
) -> list[BaselineBundle]:
    by_mode: dict[FeatureMode, tuple[EngineFeatures, pd.DataFrame]] = {}
    bundles = []
    for row in selected.itertuples(index=False):
        if row.feature_mode not in by_mode:
            generator = EngineFeatures(config, row.feature_mode).fit(train)
            by_mode[row.feature_mode] = (generator, generator.transform(train))
        generator, features = by_mode[row.feature_mode]
        model = make_regressor(row.model, config).fit(features, train[f"rul_{row.target}"])
        metadata = {
            "subset": data.subset,
            "model": row.model,
            "feature_mode": row.feature_mode,
            "target": row.target,
            "feature_columns": features.columns.tolist(),
            "retained_sensors": generator.sensors_,
            "dropped_sensors": generator.sensor_profile_.query("status != 'retained'")[
                "status"
            ].to_dict(),
            "training_config": asdict(config),
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in ("joblib", "numpy", "pandas", "scikit-learn", "scipy", "xgboost")
            },
        }
        bundles.append(BaselineBundle(generator, model, metadata))
    return bundles


def run_experiment(data: DataConfig, config: TrainingConfig) -> dict:
    """Rank all candidates on held-out engines and refit before opening the official test."""
    train_path, test_path, label_path = raw_paths(data.raw_dir, data.subset)
    raw_train = load_observations(train_path)
    validate_observations(raw_train, SUBSETS[data.subset][0])
    train = add_training_rul(raw_train, config.rul_cap)
    fitting, validation = split_engines(train, config.validation_fraction, config.seed)
    endpoints = validation_endpoints(validation, config.validation_cutoff_fractions, config.seed)
    endpoints = endpoints.rename(columns={"rul_linear": "rul"})
    scores, validation_predictions, fitted, profile = _validation_run(
        fitting, validation, endpoints, config
    )
    selected = scores.drop_duplicates("model")
    best = selected.iloc[0]
    best_key = (best["model"], best["feature_mode"], best["target"])
    best_pipeline, best_features = fitted[best_key]
    importance = _importance(best_pipeline, best_features, endpoints["rul"], config, "sensor")
    temporal = scores.loc[scores["feature_mode"].eq("temporal")].iloc[0]
    temporal_model, temporal_features = fitted[(temporal["model"], "temporal", temporal["target"])]
    family_importance = _importance(
        temporal_model, temporal_features, endpoints["rul"], config, "family"
    )
    bundles = refit_candidates(train, selected, data, config)

    # The official test observations and labels are read only after ranking and refitting.
    test = load_observations(test_path)
    validate_observations(test, SUBSETS[data.subset][1])
    labels = load_terminal_labels(label_path)
    test_last = terminal_observations(test)
    test_endpoints = attach_terminal_labels(test_last, labels)
    test_scores, test_predictions = [], []
    for bundle in bundles:
        model = bundle.metadata["model"]
        mode = bundle.metadata["feature_mode"]
        target = bundle.metadata["target"]
        predicted = bundle.predict(test).loc[test_last.index].to_numpy()
        test_scores.append(
            {
                "model": model,
                "feature_mode": mode,
                "target": target,
                **regression_metrics(test_endpoints["rul"], predicted),
            }
        )
        test_predictions.append(_predictions(test_endpoints, predicted, model, mode, target))

    winner = bundles[0]
    winner.metadata["raw_sha256"] = {
        path.name: sha256(path) for path in (train_path, test_path, label_path)
    }
    model_path = data.models_dir() / "best.joblib"
    save_bundle(winner, model_path)
    reloaded = load_bundle(model_path)
    np.testing.assert_allclose(
        reloaded.predict(test).loc[test_last.index],
        test_predictions[0]["predicted_rul"],
        rtol=0,
        atol=0,
    )

    summary = {
        "winner": winner.metadata,
        "validation": selected.to_dict(orient="records"),
        "official_test": test_scores,
        "training_engine_ids": sorted(fitting["unit_id"].unique().tolist()),
        "validation_endpoints": endpoints[["unit_id", "cycle"]].to_dict(orient="records"),
        "official_test_engines": len(test_endpoints),
        "temporal_importance_candidate": temporal[["model", "target"]].to_dict(),
    }
    output = data.metrics_dir()
    write_json(output / "baseline_summary.json", summary)
    write_json(data.models_dir() / "metadata.json", winner.metadata)
    for filename, table in {
        "validation_candidates": scores,
        "validation_predictions": validation_predictions,
        "official_test_metrics": pd.DataFrame(test_scores),
        "official_test_predictions": pd.concat(test_predictions, ignore_index=True),
        "sensor_filter": profile.reset_index(),
        "sensor_importance": importance,
        "feature_family_importance": family_importance,
    }.items():
        table.to_csv(output / f"{filename}.csv", index=False)
    return summary
