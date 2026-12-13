"""Run the ADR 018 sensor fault experiment: how much do faults hurt RUL, and are they noticed?

Stages: ``importance`` reproduces (or loads) the Day 2 fold models of repeat 0, checks them
against ``cv_predictions``, and ranks the GRU's sensors by grouped permutation importance
(the top three define the sensor pairs); ``faults`` injects every fault into raw windows and
measures the models, the ADR 017 detectors, and the rule-based checks; ``all`` runs both.
Only training files are read: no official test or label file is opened, and no model is trained
on faulty data. Needs the optional ``dl`` extra and the CV outputs of ADR 006.
"""

import argparse
import json
import time

from aeropredict.config import load_data_config, load_training_config
from aeropredict.evaluation.anomaly import clean as json_safe
from aeropredict.evaluation.conformal_cv import load_oof
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.robustness.experiment import (
    BUDGET_MINUTES,
    DETECTORS,
    MODEL_KEYS,
    REPRODUCTION_TOLERANCE,
    TRAIN_ORDER,
    attach_models,
    build_context,
    example_trajectory,
    fit_monitors,
    grouped_permutation_importance,
    repeat_zero_context_folds,
    reproduction_check,
    run_scenarios,
    sensor_sets,
    skipped_points,
    top_pairs,
)
from aeropredict.robustness.faults import FAULTS, sensor_sigma
from aeropredict.utils.logger import configure_logging

IMPORTANCE_FILE = "sensor_faults_importance.json"


def prepare(args: argparse.Namespace):
    """Load data, build the five repeat-0 contexts, and attach the fold models."""
    import torch

    config = load_training_config()
    data = load_data_config("FD001")
    out = data.metrics_dir()
    configure_logging(out / "sensor_faults.jsonl")
    torch.set_num_threads(config.deep.num_threads)
    train = load_training_frame(data, config)
    contexts = [build_context(fold, config) for fold in repeat_zero_context_folds(train, config)]
    ran, training = attach_models(
        contexts,
        config,
        data.models_dir() / "sensor_fault_fold_models",
        args.models,
        args.budget_minutes,
    )
    check = reproduction_check(contexts, load_oof(out))
    return config, data, train, contexts, ran, training, check


def importance_stage(args: argparse.Namespace) -> dict:
    """Reproduce the models, verify them, rank sensors by GRU importance, and save the pairs."""
    started = time.perf_counter()
    config, data, train, contexts, ran, training, check = prepare(args)
    worst = {
        name: max(row["max_abs_diff"] for row in check if row["model"] == name) for name in ran
    }
    table = grouped_permutation_importance(contexts, "gru")
    result = {
        "models_run": ran,
        "training": training,
        "reproduction": check,
        "reproduction_max_abs_diff": worst,
        "reproduction_exact": {
            name: bool(v <= REPRODUCTION_TOLERANCE) for name, v in worst.items()
        },
        "importance": table.to_dict("records"),
        "pairs": [list(pair) for pair in top_pairs(table)],
        "seconds": time.perf_counter() - started,
    }
    path = data.metrics_dir() / IMPORTANCE_FILE
    path.write_text(json.dumps(json_safe(result), indent=1), encoding="utf-8")
    print("reproduction max |diff| (cycles):", {k: round(v, 5) for k, v in worst.items()})
    print("GRU importance top 5:", table.head(5).to_dict("records"))
    print("pairs:", result["pairs"], "->", path)
    return result


def faults_stage(args: argparse.Namespace) -> None:
    """Evaluate every fault scenario and write the CSV, JSON, and Markdown outputs."""
    from aeropredict.robustness.analysis import summarize
    from aeropredict.robustness.report import markdown_report

    started = time.perf_counter()
    config, data, train, contexts, ran, training, check = prepare(args)
    out = data.metrics_dir()
    importance = json.loads((out / IMPORTANCE_FILE).read_text(encoding="utf-8"))
    pairs = [tuple(pair) for pair in importance["pairs"]]
    threads = config.deep.num_threads
    tick = time.perf_counter()
    for ctx in contexts:
        fit_monitors(ctx, config, DETECTORS, threads)
    monitor_seconds = time.perf_counter() - tick
    sigma = sensor_sigma(train, contexts[0].sensors)
    sets = sensor_sets(contexts[0].sensors, pairs)
    tick = time.perf_counter()
    clean, scenarios = run_scenarios(
        contexts, config, ran, sets, sigma, config.seed, FAULTS, progress=lambda m: print(m)
    )
    scenario_seconds = time.perf_counter() - tick
    timings = {
        "models": {name: sum(training["seconds"].get(name, [])) for name in ran},
        "monitors": monitor_seconds,
        "scenarios": scenario_seconds,
    }
    rows, summary = summarize(
        clean,
        scenarios,
        contexts,
        ran,
        sigma,
        pairs,
        {
            "reproduction": check,
            "importance": importance["importance"],
            "training": training,
            "points": skipped_points(contexts),
            "timings": timings,
            "skipped_models": {
                **{
                    m: "skipped by the ADR 018 compute rule: the 60 minute budget was used up "
                    "by the fold-model reproduction (see the ADR addendum)"
                    for m in TRAIN_ORDER
                    if m not in args.models
                },
                **training["skipped"],
            },
        },
        train,
        config,
    )
    rows.to_csv(out / "sensor_faults.csv", index=False)
    main = "gru" if "gru" in ran else None
    if main:
        freeze = rows[
            (rows["model"] == main) & (rows["fault"] == "freeze") & (rows["kind"] == "single")
        ]
        worst = freeze.loc[freeze["rmse_increase"].idxmax(), "sensors"]
        example = example_trajectory(
            contexts[0], main, worst, dict(zip(contexts[0].sensors, sigma, strict=True))
        )
        example.to_csv(out / "sensor_faults_example.csv", index=False)
        summary["example"] = {
            "unit_id": int(example["unit_id"].iloc[0]),
            "sensor": worst,
            "onset_cycle": int(example["onset_cycle"].iloc[0]),
        }
    timings["total_faults_stage"] = time.perf_counter() - started
    summary["timings"] = timings
    (out / "sensor_faults_summary.json").write_text(
        json.dumps(json_safe(summary), indent=1), encoding="utf-8"
    )
    (out / "sensor_faults.md").write_text(markdown_report(summary, rows), encoding="utf-8")
    print("timings (s):", json_safe(timings))
    print("Wrote", out / "sensor_faults.csv", out / "sensor_faults_summary.json")


def main() -> None:
    """Parse arguments and run the requested stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("importance", "faults", "all"), default="all")
    parser.add_argument("--models", nargs="+", default=list(MODEL_KEYS), choices=list(MODEL_KEYS))
    parser.add_argument("--budget-minutes", type=float, default=BUDGET_MINUTES)
    args = parser.parse_args()
    if args.stage in ("importance", "all"):
        importance_stage(args)
    if args.stage in ("faults", "all"):
        faults_stage(args)


if __name__ == "__main__":
    main()
