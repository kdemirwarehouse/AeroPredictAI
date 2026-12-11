"""Refit the best variant of each family on all training engines and score NASA test once.

Run only after ``selection.json`` is frozen and committed (ADR 008). The selection is never
changed by the test outcome.
"""

import json
import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd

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
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.benchmark import assign_band, band_labels
from aeropredict.evaluation.metrics import regression_metrics
from aeropredict.models.baseline import load_bundle, save_bundle
from aeropredict.models.experiment import refit_candidates
from aeropredict.utils.logger import write_json

LOGGER = logging.getLogger(__name__)
DEEP = ("mlp", "cnn", "lstm", "gru")
SEEDS = (42, 43, 44)
METRICS_FILE = "day2_official_test_metrics.csv"
# float32 networks give different low bits for different batch shapes; 1e-4 cycles is negligible.
RELOAD_TOLERANCE = 1e-4


def band_rmse(truth: np.ndarray, estimate: np.ndarray, limit: int) -> dict[str, float]:
    """RMSE inside the true-RUL bands (the 150+ band is empty for FD001 test)."""
    bands = assign_band(truth, limit)
    error = estimate - truth
    return {
        f"rmse_{band}": float(np.sqrt(np.mean(error[bands == band] ** 2)))
        if (bands == band).any()
        else float("nan")
        for band in band_labels(limit)[:3]
    }


def _score(truth: np.ndarray, estimate: np.ndarray, limit: int) -> dict[str, float]:
    return {**regression_metrics(truth, estimate), **band_rmse(truth, estimate, limit)}


def run_final(data: DataConfig, config: TrainingConfig, force: bool = False) -> dict:
    """Refit family-best variants, score the 100 official endpoints, and save the winner."""
    output = data.metrics_dir()
    if (output / METRICS_FILE).exists() and not force:
        raise FileExistsError("The Day 2 official test was already scored; pass --force to redo")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    train_path, test_path, label_path = raw_paths(data.raw_dir, data.subset)
    raw_train = load_observations(train_path)
    validate_observations(raw_train, SUBSETS[data.subset][0])
    train = add_training_rul(raw_train, config.rul_cap)

    families = selection["family_best"]
    baseline_rows = pd.DataFrame(
        [v for v in families.values() if v["model"] not in DEEP],
        columns=["model", "feature_mode", "target"],
    )
    bundles = {b.metadata["model"]: b for b in refit_candidates(train, baseline_rows, data, config)}
    deep_members: dict[str, list] = {}
    if any(v["model"] in DEEP for v in families.values()):
        from aeropredict.deep.training import DeepRegressor  # needs the `dl` extra

        for info in (v for v in families.values() if v["model"] in DEEP):
            deep_members[info["model"]] = [
                DeepRegressor(info["model"], config, seed).fit(train, info["final_epochs"])
                for seed in SEEDS
            ]

    # The official test files are opened only now, after every model is fitted.
    test = load_observations(test_path)
    validate_observations(test, SUBSETS[data.subset][1])
    terminal = terminal_observations(test)
    endpoints = attach_terminal_labels(terminal, load_terminal_labels(label_path))
    # attach_terminal_labels resets the index, so take row labels from the test frame itself.
    last = terminal.index
    if not np.array_equal(test.loc[last, "unit_id"].to_numpy(), endpoints["unit_id"].to_numpy()):
        raise AssertionError("Test endpoint rows are not aligned with the official labels")
    truth = endpoints["rul"].to_numpy(dtype=float)
    limit = selection["selection_max_rul"]

    rows, predictions, spread = [], [], []
    ensemble: dict[str, np.ndarray] = {}
    for family, info in families.items():
        name = info["model"]
        base = {"family": family, **{k: info[k] for k in ("model", "feature_mode", "target")}}
        if name in DEEP:
            members = deep_members[name]
            per_seed = np.stack([m.predict(test, last) for m in members])
            estimate = per_seed.mean(axis=0)
            seed_scores = [_score(truth, e, limit) for e in per_seed]
            for seed, score in zip(SEEDS, seed_scores, strict=True):
                spread.append({**base, "seed": seed, **score})
            extra = {
                "epochs": info["final_epochs"],
                "seeds": len(SEEDS),
                "rmse_seed_std": float(np.std([s["rmse"] for s in seed_scores], ddof=1)),
                "rmse_seed_min": min(s["rmse"] for s in seed_scores),
                "rmse_seed_max": max(s["rmse"] for s in seed_scores),
            }
        else:
            estimate = bundles[name].predict(test).loc[last].to_numpy()
            extra = {}
        ensemble[family] = estimate
        rows.append(
            {**base, **_score(truth, estimate, limit), **extra, "cv_rmse": info["cv_rmse_mean"]}
        )
        predictions.append(
            endpoints[["unit_id", "cycle", "rul"]].assign(
                **base, predicted_rul=estimate, error=estimate - truth
            )
        )
        LOGGER.info("Scored family", extra={"details": rows[-1]})

    chosen_name = selection["selected_fields"]["model"]
    chosen = next(f for f, v in families.items() if v["model"] == chosen_name)
    model_dir = data.models_dir()
    metadata = {
        "subset": data.subset,
        "family": chosen,
        "selection": selection["selected"],
        "cv_rmse_mean": families[chosen]["cv_rmse_mean"],
        "python": platform.python_version(),
        "raw_sha256": {p.name: sha256(p) for p in (train_path, test_path, label_path)},
    }
    if chosen_name in DEEP:
        from aeropredict.deep.bundle import bundle_state, load_deep_bundle, save_deep_bundle

        path = model_dir / "day2_selected.pt"
        epochs = families[chosen]["final_epochs"]
        save_deep_bundle(
            bundle_state(deep_members[chosen_name], list(SEEDS), epochs, metadata), path
        )
        reloaded = load_deep_bundle(path).predict(test).loc[last].to_numpy()
    else:
        path = model_dir / "day2_selected.joblib"
        save_bundle(bundles[chosen_name], path)
        reloaded = load_bundle(path).predict(test).loc[last].to_numpy()
    reload_gap = float(np.max(np.abs(reloaded - ensemble[chosen])))
    if reload_gap > RELOAD_TOLERANCE:
        raise AssertionError(f"Reloaded bundle differs from fitted models by {reload_gap}")

    summary = {
        "selected": selection["selected"],
        "selected_family": chosen,
        "bundle": str(path),
        "bundle_reload_max_abs_difference": reload_gap,
        "seeds": list(SEEDS),
        "official_test_engines": len(endpoints),
        "test_rul_range": [float(truth.min()), float(truth.max())],
        "metadata": metadata,
    }
    write_json(output / "day2_final.json", summary)
    write_json(model_dir / "day2_selected_metadata.json", metadata)
    pd.DataFrame(spread).to_csv(output / "day2_seed_spread.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "day2_official_test_predictions.csv", index=False
    )
    pd.DataFrame(rows).to_csv(output / METRICS_FILE, index=False)
    return summary


def official_paths(directory: Path) -> dict[str, Path]:
    """Locations of the Day 2 official-test outputs."""
    return {name: directory / name for name in (METRICS_FILE, "day2_official_test_predictions.csv")}
