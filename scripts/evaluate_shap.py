"""Run ADR 021 explanations and faithfulness checks using trusted cached models.

Only FD001 and FD003 training files are read. Run with the optional xai and dl extras.
Matching raw SHAP caches are reused on reruns.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import pandas as pd

from aeropredict.config import load_data_config, load_training_config
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.explain.experiment import (
    FAULTS,
    RUL_MAX,
    TRANSFER_XGBOOST,
    cycle_reference,
    evaluation_folds,
    points_for,
    transfer_batches,
    tree_batch,
    verify_predictions,
    window_fold,
)
from aeropredict.explain.faithfulness import BOOTSTRAP_RESAMPLES, DELETION_COUNTS, RANDOM_REPEATS
from aeropredict.explain.report import (
    fault_points,
    markdown,
    summarize,
    summarize_faults,
    summarize_transfer,
)
from aeropredict.explain.shap_values import BACKGROUND_SIZE, GRADIENT_DRAWS, SEED, TREE_TOLERANCE
from aeropredict.maintenance.predictions import load_cached_fold_model
from aeropredict.robustness.faults import FAULT_STEPS, SCALE_FACTOR

BUDGET_SECONDS = 60 * 60
GRU_THREADS = 2
FAULT_WORKERS = 3


def log_check(batch, reference, checks, name, *, transfer=False):
    """Record agreement with the clipped predictions of the previous experiment."""
    gap = verify_predictions(batch, reference, transfer=transfer)
    checks[name] = gap
    reuse = " (cache hit)" if batch.cached else ""
    print(f"{name}: {len(batch.points)} points, {batch.seconds:.2f} s{reuse}", flush=True)


def fd001_batches(source, config, data, result):
    """Run the five XGBoost folds first, then the five clean GRU folds."""
    folds = evaluation_folds(source, config)
    cache = data.metrics_dir() / "shap_cache"
    models = data.models_dir() / "sensor_fault_fold_models"
    reference = cycle_reference(data)
    batches, gru_folds = [], []
    for name in ("xgboost", "gru"):
        paths = [models / f"fold{fold.fold}_{name}.joblib" for fold in folds]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            result["skipped"][f"FD001 {name}"] = f"missing saved weights: {', '.join(missing)}"
            continue
        started = perf_counter()
        for fold, path in zip(folds, paths, strict=True):
            if name == "xgboost":
                pipeline = load_cached_fold_model(models, fold.fold, name)["pipeline"]
                batch = tree_batch(
                    fold,
                    points_for(fold),
                    pipeline,
                    path,
                    config,
                    cache / f"xgboost_fold{fold.fold}.npz",
                )
            else:
                batch = window_fold(fold, models, cache).clean()
                gru_folds.append((fold, batch))
            log_check(batch, reference, result["prediction_gaps"], f"FD001 {name} fold {fold.fold}")
            batches.append(batch)
        result["timings"][f"FD001 {name}"] = perf_counter() - started
    return batches, gru_folds


def project(seconds_per_window, points, deadline):
    """Return a skip reason if the projected work exceeds the remaining run budget."""
    needed, remaining = seconds_per_window * points, deadline - perf_counter()
    if needed > remaining:
        return f"projected {needed / 60:.1f} min with {max(0, remaining) / 60:.1f} min left"
    return None


def run_transfer(source, config, data, result, seconds_per_window, deadline):
    """Explain the saved source-fitted models on the FD003 training cutoffs."""
    target_data = load_data_config("FD003")
    missing = [
        label
        for label, name in (("GRU", "day2_selected.pt"), ("XGBoost", TRANSFER_XGBOOST))
        if not (data.models_dir() / name).is_file()
    ]
    for label in missing:
        result["skipped"][f"FD003 {label}"] = "ADR 012 source-fitted checkpoint unavailable"
    if len(missing) == 2:
        return
    started = perf_counter()
    try:
        target = load_training_frame(target_data, config)
        clusters = pd.read_csv(target_data.metrics_dir() / "transfer_clusters.csv")
    except FileNotFoundError as error:
        result["skipped"]["FD003 transfer"] = f"missing training-study input {error.filename}"
        return
    target_points = sum(len(points_for(fold)) for fold in evaluation_folds(target, config))
    reason = (
        project(seconds_per_window, target_points * 3, deadline) if "GRU" not in missing else None
    )
    if reason:
        result["skipped"]["FD003 transfer"] = reason
        return
    reference = cycle_reference(target_data)
    batches = []
    for batch in transfer_batches(
        source, target, config, data.models_dir(), target_data.metrics_dir() / "shap_cache"
    ):
        log_check(
            batch, reference, result["prediction_gaps"], f"FD003 {batch.model}", transfer=True
        )
        batches.append(batch)
    summarize_transfer(batches, clusters, target_data.metrics_dir(), result)
    result["timings"]["FD003 transfer"] = perf_counter() - started


def fault_fold(fold, models, cache, deadline):
    """Compute one independent fold in a separate process with a single Torch thread."""
    import torch

    torch.set_num_threads(1)
    started = perf_counter()
    prepared = window_fold(fold, models, cache)
    clean = prepared.clean(deletion=False)
    frames, hits = [], 0
    for fault, index, eligible, faulty in prepared.fault_batches(deadline):
        frames.append(fault_points(clean, faulty, eligible, index, fault))
        hits += int(faulty.cached)
    return frames, hits, perf_counter() - started


def run_faults(gru_folds, data, result, seconds_per_window, deadline):
    """Measure how the GRU attributions shift under the ADR 018 injections."""
    if not gru_folds:
        result["skipped"]["FD001 sensor faults"] = "no clean GRU fold explanations"
        return
    work = [
        int(batch.points["cycle"].ge(FAULT_STEPS).sum()) * len(batch.sensors) * len(FAULTS)
        for _, batch in gru_folds
    ]
    # Five folds on three workers take two waves. The longest fold budgets each wave.
    waves = (len(gru_folds) + FAULT_WORKERS - 1) // FAULT_WORKERS
    reason = project(seconds_per_window, min(sum(work), waves * max(work)), deadline)
    if reason:
        result["skipped"]["FD001 sensor faults"] = reason
        return
    started = perf_counter()
    frames, hits = [], 0
    models = data.models_dir() / "sensor_fault_fold_models"
    metrics = data.metrics_dir()
    try:
        with ProcessPoolExecutor(max_workers=FAULT_WORKERS) as pool:
            tasks = [
                pool.submit(fault_fold, fold, models, metrics / "shap_cache", deadline)
                for fold, _ in gru_folds
            ]
            for (fold, _), task in zip(gru_folds, tasks, strict=True):
                fold_frames, fold_hits, seconds = task.result()
                frames.extend(fold_frames)
                hits += fold_hits
                print(f"GRU fold {fold.fold} faults: {seconds:.1f} s", flush=True)
    except TimeoutError as error:
        result["skipped"]["FD001 sensor faults"] = str(error)
    else:
        summarize_faults(frames, metrics, result)
        result["fault_cache_hits"] = hits
    result["fault_cutoffs_skipped"] = sum(
        int(batch.points["cycle"].lt(FAULT_STEPS).sum()) for _, batch in gru_folds
    )
    result["timings"]["FD001 sensor faults"] = perf_counter() - started


def main():
    """Keep SHAP optional and persist results, settings, limitations, and runtimes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "fd001"), default="all")
    parser.add_argument(
        "--budget-minutes",
        type=float,
        default=BUDGET_SECONDS / 60,
        help="use a shorter runtime budget when resuming a partially cached run",
    )
    args = parser.parse_args()
    budget = args.budget_minutes * 60
    if not 0 < budget <= BUDGET_SECONDS:
        parser.error("--budget-minutes must be positive and at most 60")
    try:
        shap_version = version("shap")
        import torch
    except (PackageNotFoundError, ImportError):
        parser.error("install the optional extras with python -m pip install -e '.[xai,dl]'")
    torch.set_num_threads(GRU_THREADS)
    started = perf_counter()
    deadline = started + budget
    config = load_training_config()
    data = load_data_config("FD001")
    metrics = data.metrics_dir()
    metrics.mkdir(parents=True, exist_ok=True)
    source = load_training_frame(data, config)
    result = {
        "settings": {
            "shap_version": shap_version,
            "seed": SEED,
            "background_windows": BACKGROUND_SIZE,
            "gradient_draws": GRADIENT_DRAWS,
            "deletion_k": list(DELETION_COUNTS),
            "random_repeats": RANDOM_REPEATS,
            "engine_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "tree_additivity_tolerance": TREE_TOLERANCE,
            "rul_max": RUL_MAX,
            "fault_steps": FAULT_STEPS,
            "scale_factor": SCALE_FACTOR,
            "budget_seconds": budget,
            "gru_threads": GRU_THREADS,
            "fault_workers": FAULT_WORKERS,
        },
        "timings": {},
        "skipped": {},
        "prediction_gaps": {},
    }
    batches, gru_folds = fd001_batches(source, config, data, result)
    if not batches:
        parser.error(f"no saved FD001 model sets are available: {result['skipped']}")
    result["fd001_cache_hits"] = sum(batch.cached for batch in batches)
    summarize(batches, metrics, metrics / "sensor_faults_importance.json", result)
    if args.stage == "all":
        measured = [batch.seconds / len(batch.points) for _, batch in gru_folds if not batch.cached]
        seconds_per_window = float(np.mean(measured)) if measured else 0.1
        run_transfer(source, config, data, result, seconds_per_window, deadline)
        run_faults(gru_folds, data, result, seconds_per_window, deadline)
    else:
        result["skipped"]["FD003 transfer and FD001 sensor faults"] = "stage fd001 requested"
    result["timings"]["total"] = perf_counter() - started
    (metrics / "shap_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (metrics / "shap_summary.md").write_text(markdown(result), encoding="utf-8")
    print(f"Wrote {metrics / 'shap_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
