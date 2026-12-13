"""Run the ADR 020 maintenance simulation: S1 (FD001) and S2 (FD003 transfer).

Stage ``predictions`` writes the per-cycle estimate cache (every cycle of every engine and model,
plus the autoencoder warning) once; stage ``simulate`` reads only that cache. Only training files
are read: no official test or label file is opened (no test-ledger row), and no RUL model is
refitted except the ADR 012 XGBoost transfer model (seconds). The S1 fold models are the repeat-0
models cached by ADR 018 (``scripts/evaluate_sensor_faults.py --stage importance``).

The whole run has a budget of 60 minutes: if S2 is projected beyond it, S1 is finished and S2 is
skipped with the reason recorded.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from aeropredict.config import load_data_config, load_training_config
from aeropredict.evaluation.anomaly import clean
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.maintenance import predictions as cache
from aeropredict.maintenance.analysis import BOOTSTRAP_SEED, RESAMPLES, summarize
from aeropredict.maintenance.policies import LEAD, WARNING_RUN
from aeropredict.maintenance.report import results_markdown
from aeropredict.maintenance.simulator import (
    MODELS,
    RATIOS,
    T_GRID,
    TAU_GRID,
    crossfit_s1,
    prepare_cycle_table,
    transfer_s2,
)
from aeropredict.utils.logger import configure_logging

BUDGET_MINUTES = 60.0


def read_meta(path: Path) -> dict:
    """Read the cache metadata written by the predictions stage (empty if none)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def build_s1(args, config, out: Path, meta: dict) -> pd.DataFrame:
    """Produce (or load) the S1 cycle table."""
    path = out / cache.CACHE_NAME
    if path.is_file() and not args.refresh:
        return pd.read_csv(path)
    train = load_training_frame(load_data_config("FD001"), config)
    started = time.perf_counter()
    models = load_data_config("FD001").models_dir() / "sensor_fault_fold_models"
    table, info = cache.s1_cycle_table(train, config, models, config.deep.num_threads)
    info["seconds_total"] = time.perf_counter() - started
    info["integrity"] = cache.finite_check(table)
    info["checks"] = cache.check_s1(table, pd.read_csv(out / "cv_predictions.csv"))
    meta["S1"] = info
    table.to_csv(path, index=False)
    print(f"S1 cycle table: {len(table)} rows in {info['seconds_total']:.0f} s", info["checks"])
    return table


def build_s2(args, config, out: Path, target_out: Path, meta: dict) -> pd.DataFrame:
    """Produce (or load) the S2 cycle table of the FD003 training engines."""
    path = target_out / cache.CACHE_NAME
    if path.is_file() and not args.refresh:
        return pd.read_csv(path)
    source = load_training_frame(load_data_config("FD001"), config)
    target = load_training_frame(load_data_config("FD003"), config)
    started = time.perf_counter()
    bundle = load_data_config("FD001").models_dir() / "day2_selected.pt"
    table, info = cache.s2_cycle_table(source, target, config, bundle, config.deep.num_threads)
    info["seconds_total"] = time.perf_counter() - started
    info["integrity"] = cache.finite_check(table)
    info["checks"] = cache.check_s2(table, pd.read_csv(target_out / "transfer_predictions.csv"))
    meta["S2"] = info
    table.to_csv(path, index=False)
    print(f"S2 cycle table: {len(table)} rows in {info['seconds_total']:.0f} s", info["checks"])
    return table


def simulate(table: pd.DataFrame, source: pd.DataFrame | None, ratios) -> tuple:
    """Cross-fit S1 (``source`` is None) or transfer S2 for both models."""
    outcomes, selections = [], []
    for model in MODELS:
        if source is None:
            part = crossfit_s1(table, model, ratios)
        else:
            part = transfer_s2(source, table, model, ratios)
        outcomes.append(part[0])
        selections.append(part[1])
    return pd.concat(outcomes, ignore_index=True), pd.concat(selections, ignore_index=True)


def main() -> None:
    """Build the caches, simulate, and write the result files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("predictions", "simulate", "all"), default="all")
    parser.add_argument("--scenarios", nargs="+", choices=("S1", "S2"), default=["S1", "S2"])
    parser.add_argument("--refresh", action="store_true", help="regenerate the cycle caches")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--budget-minutes", type=float, default=BUDGET_MINUTES)
    args = parser.parse_args()
    config = load_training_config()
    out = load_data_config("FD001").metrics_dir()
    target_out = load_data_config("FD003").metrics_dir()
    configure_logging(out / "maintenance.jsonl")
    started = time.perf_counter()
    meta_path = out / cache.META_NAME
    meta = read_meta(meta_path)
    timings: dict[str, float] = {}
    skipped: dict[str, str] = {}

    tick = time.perf_counter()
    s1 = build_s1(args, config, out, meta) if "S1" in args.scenarios else None
    timings["s1_predictions"] = time.perf_counter() - tick
    meta_path.write_text(json.dumps(clean(meta), indent=1), encoding="utf-8")
    if args.stage == "predictions" and "S2" not in args.scenarios:
        return

    outcomes, selections = [], []
    if s1 is not None and args.stage != "predictions":
        tick = time.perf_counter()
        table = prepare_cycle_table(s1)
        part = simulate(table, None, RATIOS)
        outcomes.append(part[0])
        selections.append(part[1])
        timings["s1_simulation"] = time.perf_counter() - tick
        print(f"S1 simulated in {timings['s1_simulation']:.0f} s", flush=True)

    s2_table = None
    if "S2" in args.scenarios:
        s1_seconds = meta.get("S1", {}).get("seconds_total", 0.0) + timings.get("s1_simulation", 0)
        elapsed = time.perf_counter() - started
        if (elapsed + s1_seconds) / 60 > args.budget_minutes:
            skipped["S2"] = (
                f"projected {(elapsed + s1_seconds) / 60:.0f} minutes (elapsed "
                f"{elapsed / 60:.0f} + S1 time {s1_seconds / 60:.0f}) beyond the "
                f"{args.budget_minutes:.0f}-minute budget"
            )
            print("S2 skipped:", skipped["S2"])
        else:
            tick = time.perf_counter()
            s2_table = build_s2(args, config, out, target_out, meta)
            timings["s2_predictions"] = time.perf_counter() - tick
            meta_path.write_text(json.dumps(clean(meta), indent=1), encoding="utf-8")
    if args.stage == "predictions":
        return

    clusters = None
    if s2_table is not None:
        tick = time.perf_counter()
        if s1 is None:
            s1 = pd.read_csv(out / cache.CACHE_NAME)
        part = simulate(prepare_cycle_table(s2_table), prepare_cycle_table(s1), RATIOS)
        outcomes.append(part[0])
        selections.append(part[1])
        timings["s2_simulation"] = time.perf_counter() - tick
        clusters = pd.read_csv(target_out / "transfer_clusters.csv")[["unit_id", "cluster"]]
        print(f"S2 simulated in {timings['s2_simulation']:.0f} s", flush=True)

    outcomes = pd.concat(outcomes, ignore_index=True)
    selections = pd.concat(selections, ignore_index=True)
    tick = time.perf_counter()
    summary = summarize(outcomes, args.resamples, BOOTSTRAP_SEED)
    by_cluster = {}
    if clusters is not None:
        s2 = outcomes[outcomes["scenario"] == "S2"].merge(clusters, on="unit_id", validate="m:1")
        for label, part in s2.groupby("cluster"):
            relabelled = part.assign(scenario=f"S2 cluster {label}")
            by_cluster.update(summarize(relabelled, args.resamples, BOOTSTRAP_SEED))
    timings["bootstrap"] = time.perf_counter() - tick
    timings["total"] = time.perf_counter() - started
    results = {
        "settings": {
            "lead": LEAD,
            "planned_cost": 1.0,
            "ratios": list(RATIOS),
            "main_ratio": 10,
            "T_grid": [T_GRID[0], T_GRID[-1], 5],
            "tau_grid": [TAU_GRID[-1], TAU_GRID[0], 2],
            "warning_run": WARNING_RUN,
            "resamples": args.resamples,
            "seed": BOOTSTRAP_SEED,
            "models": list(MODELS),
        },
        "scenarios": summary,
        "clusters": by_cluster,
        "cache": meta,
        "skipped": skipped,
        "timings": timings,
    }
    outcomes.to_csv(out / "maintenance_outcomes.csv", index=False)
    selections.to_csv(out / "maintenance_selections.csv", index=False)
    (out / "maintenance_results.json").write_text(
        json.dumps(clean(results), indent=1), encoding="utf-8"
    )
    (out / "maintenance_results.md").write_text(
        results_markdown(results, selections), encoding="utf-8"
    )
    print("timings (s):", {k: round(v) for k, v in timings.items()})
    print("Wrote", out / "maintenance_results.json")


if __name__ == "__main__":
    main()
