"""Build the ADR 022 cycle cache from the ADR 020 base and reproduced fold predictions."""

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from itertools import takewhile
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig, load_data_config, load_training_config
from aeropredict.evaluation.cross_validation import Fold, protocol_folds
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.features.engineering import EngineFeatures
from aeropredict.maintenance.predictions import CACHE_NAME, CHECK_TOLERANCE, load_cached_fold_model
from aeropredict.models.baseline import make_regressor, predict_nonnegative

VARIANTS = {
    "linear_regression": "temporal",
    "random_forest": "temporal",
    "xgboost": "temporal",
    "mlp": "window",
    "cnn_v2": "window",
    "lstm": "window",
    "gru": "window",
    "transformer": "window",
    "patchtst": "window",
    "dummy": "temporal",
}
ORDER = (
    "linear_regression",
    "random_forest",
    "mlp",
    "cnn_v2",
    "lstm",
    "transformer",
    "patchtst",
    "dummy",
)
BASE = ("gru", "xgboost")
KEYS = ["fold", "unit_id", "cycle", "true_rul"]
EXTENDED_CACHE = "cost_ranking_cycle_predictions.csv"
PREDICTION_META = "cost_ranking_prediction_meta.json"
ANALYSIS_RESERVE = 300
# Historical one-fold runtimes, used only when deciding whether there is time for a pilot.
PILOT_SECONDS = {"mlp": 10, "cnn_v2": 30, "transformer": 60, "patchtst": 480}


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        temp = Path(stream.name)
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path: Path, value: dict) -> None:
    """Write a machine-readable study artifact atomically."""
    _atomic_write(
        path,
        lambda temp: temp.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        ),
    )


def save_csv(path: Path, table: pd.DataFrame) -> None:
    """Publish a completed table atomically."""
    _atomic_write(path, lambda temp: table.to_csv(temp, index=False))


def published_scores(card: dict) -> pd.DataFrame:
    """Check the frozen candidate variants and read both historical benchmark RMSEs."""
    if card["protocol"]["folds_used"] != 15 or card["protocol"]["selection_max_rul"] != 150:
        raise ValueError("ADR 022 requires the full 15-fold FD001 benchmark card")
    bands = {
        (row["model"], row["feature_mode"], row["target"]): row["rmse"]
        for row in card["bands"]
        if row["rul_band"] == "0-30"
    }
    rows = []
    for model, mode in VARIANTS.items():
        candidates = [row for row in card["ranking"] if row["model"] == model]
        best = min(candidates, key=lambda row: row["rmse_mean"])
        variant = (model, mode, "piecewise")
        if (best["feature_mode"], best["target"]) != variant[1:]:
            raise ValueError(f"The benchmark winner disagrees with the ADR 022 variant for {model}")
        rows.append(
            {
                "model": model,
                "feature_mode": mode,
                "target": "piecewise",
                "cv_rmse": best["rmse_mean"],
                "near_failure_rmse": bands[variant],
            }
        )
    return pd.DataFrame(rows)


def add_cycle_column(base: pd.DataFrame, predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    """Align one complete candidate by cycle keys and preserve every base column."""
    column = f"pred_{model}"
    if column in base:
        raise ValueError(f"Prediction column {column} already exists")
    if len(base) != len(predictions) or len(base) != len(base.drop_duplicates(KEYS)):
        raise ValueError("Candidate must cover the same unique cycle keys as the base")
    aligned = base[KEYS].merge(
        predictions[[*KEYS, column]], on=KEYS, how="left", validate="one_to_one"
    )
    values = aligned[column].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Incomplete or invalid nonnegative cycle predictions for {model}")
    return base.assign(**{column: values})


def _reference_cutoffs(oof: pd.DataFrame, model: str) -> pd.DataFrame:
    return oof[
        oof["repeat"].eq(0)
        & oof["model"].eq(model)
        & oof["feature_mode"].eq(VARIANTS[model])
        & oof["target"].eq("piecewise")
    ].rename(columns={"cutoff_cycle": "cycle"})


def cutoff_check(cycles: pd.DataFrame, oof: pd.DataFrame, model: str) -> dict:
    """Compare this candidate's repeat-0 cache with every saved validation cutoff."""
    expected = _reference_cutoffs(oof, model)
    column = f"pred_{model}"
    actual = cycles.loc[cycles["is_cutoff"], [*KEYS, column]]
    matched = expected[[*KEYS, "predicted_rul"]].merge(
        actual, on=KEYS, how="left", validate="one_to_one"
    )
    if len(matched) != 500 or len(actual) != len(matched) or matched[column].isna().any():
        raise ValueError(f"ADR 006 cutoff keys do not match for {model}")
    gap = float((matched["predicted_rul"] - matched[column]).abs().max())
    return {
        "points": len(matched),
        "max_abs_difference": gap,
        "within_tolerance": gap <= CHECK_TOLERANCE,
    }


def repeat_zero(train: pd.DataFrame, config: TrainingConfig) -> list[Fold]:
    """Return the five original repeat-zero CV folds."""
    folds = list(takewhile(lambda fold: fold.repeat == 0, protocol_folds(train, config)))
    if [fold.fold for fold in folds] != list(range(5)) or config.seed != 42:
        raise ValueError("ADR 022 requires the original seeded five-fold FD001 protocol")
    return folds


def predict_fold(
    fold: Fold, model: str, config: TrainingConfig, models_dir: Path
) -> tuple[pd.DataFrame, dict]:
    """Restore the original LSTM or reproduce a missing fold with the original CV settings."""
    started = perf_counter()
    fit_started = started
    checkpoint = models_dir / "sensor_fault_fold_models"
    restored = model == "lstm" and (checkpoint / f"fold{fold.fold}_lstm.joblib").is_file()
    if VARIANTS[model] == "window":
        if restored:
            regressor = load_cached_fold_model(checkpoint, fold.fold, model)["regressor"]
        else:
            from aeropredict.deep.training import DeepRegressor

            regressor = DeepRegressor(model, config, config.seed + fold.fold).fit(fold.fitting)
        fit_seconds = 0.0 if restored else regressor.fit_seconds_
        # Batching changes only inference memory use. Each window still uses its full prefix.
        batches = np.array_split(
            fold.validation.index.to_numpy(), (len(fold.validation) + 511) // 512
        )
        estimate = np.concatenate([regressor.predict(fold.validation, batch) for batch in batches])
    else:
        generator = EngineFeatures(config, VARIANTS[model]).fit(fold.fitting)
        features = generator.transform(fold.fitting)
        regressor = make_regressor(model, config).fit(features, fold.fitting["rul_piecewise"])
        fit_seconds = perf_counter() - fit_started
        estimate = predict_nonnegative(regressor, generator.transform(fold.validation))
    cycles = fold.validation[["unit_id", "cycle"]].assign(
        fold=fold.fold, true_rul=fold.validation["rul_linear"], **{f"pred_{model}": estimate}
    )
    info = {
        "fold": fold.fold,
        "seconds": perf_counter() - started,
        "fit_seconds": fit_seconds,
        "restored": restored,
    }
    return cycles, info


def _fold_files(data: DataConfig, model: str, fold: int) -> tuple[Path, Path]:
    root = data.metrics_dir() / "cost_ranking_fold_cache"
    path = root / f"{model}_fold{fold}.csv"
    return path, path.with_suffix(".json")


def cache_dummy_folds(data: DataConfig, base: pd.DataFrame, oof: pd.DataFrame) -> None:
    """Extend the cached per-fold Dummy constants to every cycle without another fit."""
    reference = _reference_cutoffs(oof, "dummy").groupby("fold")["predicted_rul"]
    if not reference.nunique().eq(1).all() or reference.ngroups != 5:
        raise ValueError("Dummy must have exactly one saved constant in each of the five folds")
    constants = reference.first()
    for fold, cycles in base[KEYS].groupby("fold"):
        started = perf_counter()
        path, details = _fold_files(data, "dummy", fold)
        if not (path.is_file() and details.is_file()):
            save_csv(path, cycles.assign(pred_dummy=float(constants.loc[fold])))
            elapsed = perf_counter() - started
            save_json(
                details,
                {
                    "fold": int(fold),
                    "seconds": elapsed,
                    "wall_seconds": elapsed,
                    "fit_seconds": 0.0,
                    "restored": False,
                    "source": "saved CV constant",
                },
            )


def _run_fold_worker(model: str, fold: int, timeout: float) -> None:
    """Run one worker and stop the entire owned process tree on Windows at the deadline."""
    command = [sys.executable, "-m", __name__, model, str(fold)]
    with subprocess.Popen(command) as worker:
        try:
            code = worker.wait(timeout)
        except subprocess.TimeoutExpired:
            # Windows venv launchers spawn the actual Python interpreter as a child.
            if sys.platform == "win32" and worker.poll() is None:
                subprocess.run(
                    ["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            elif worker.poll() is None:
                worker.kill()
            worker.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def build_cycle_cache(data: DataConfig, deadline: float) -> tuple[pd.DataFrame, dict]:
    """Extend the ADR 020 table sequentially, leaving partial fold files for a restart."""
    metrics = data.metrics_dir()
    base = pd.read_csv(metrics / CACHE_NAME, float_precision="round_trip")
    oof = pd.read_csv(metrics / "cv_predictions.csv")
    extended = base.copy()
    meta: dict = {"checks": {}, "skipped": {}, "folds": {}}
    for model in BASE:
        meta["checks"][model] = cutoff_check(base, oof, model)
    cache_dummy_folds(data, base, oof)
    for model in ORDER:
        records, parts = [], []
        meta["folds"][model] = records
        for fold in range(5):
            path, details = _fold_files(data, model, fold)
            if path.is_file() and details.is_file():
                info = json.loads(details.read_text(encoding="utf-8"))
                info["cache_hit"] = True
            else:
                start = perf_counter()
                remaining = deadline - start - ANALYSIS_RESERVE
                if records:
                    expected = np.mean([row["wall_seconds"] for row in records])
                    jobs_left = sum(
                        not all(output.is_file() for output in _fold_files(data, model, idx))
                        for idx in range(fold, 5)
                    )
                    projection = expected * jobs_left
                else:
                    projection = PILOT_SECONDS.get(model, 5)
                if projection > remaining:
                    meta["skipped"][model] = (
                        f"{'remaining folds' if records else 'pilot'} projected at "
                        f"{projection / 60:.1f} min with {max(remaining, 0) / 60:.1f} min available"
                    )
                    break
                print(f"{model} fold {fold} starting", flush=True)
                try:
                    _run_fold_worker(model, fold, remaining)
                except subprocess.TimeoutExpired:
                    meta["skipped"][model] = "fold stopped to preserve the analysis reserve"
                    break
                except subprocess.CalledProcessError as error:
                    meta["skipped"][model] = f"fold {fold} failed (exit {error.returncode})"
                    break
                info = json.loads(details.read_text(encoding="utf-8"))
                info["wall_seconds"] = perf_counter() - start
                info["cache_hit"] = False
                save_json(details, info)
                print(f"{model} fold {fold}: {info['wall_seconds']:.1f} s", flush=True)
            records.append(info)
            parts.append(pd.read_csv(path, float_precision="round_trip"))
        if len(parts) == 5:
            extended = add_cycle_column(extended, pd.concat(parts, ignore_index=True), model)
            meta["checks"][model] = cutoff_check(extended, oof, model)
            save_csv(metrics / EXTENDED_CACHE, extended)
        elif model in meta["skipped"]:
            print(f"Skipped {model} ({meta['skipped'][model]})", flush=True)
        save_json(metrics / PREDICTION_META, meta)
    save_csv(metrics / EXTENDED_CACHE, extended)
    return extended, meta


def _worker_main() -> None:
    """Write one fold, so the parent can enforce the budget on long fits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ORDER)
    parser.add_argument("fold", type=int, choices=range(5))
    args = parser.parse_args()
    config = load_training_config()
    data = load_data_config("FD001")
    started = perf_counter()
    fold = repeat_zero(load_training_frame(data, config), config)[args.fold]
    cycles, info = predict_fold(fold, args.model, config, data.models_dir())
    path, details = _fold_files(data, args.model, args.fold)
    save_csv(path, cycles)
    save_json(details, {**info, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    _worker_main()
