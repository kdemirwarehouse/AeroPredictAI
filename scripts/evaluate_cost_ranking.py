"""Reproduce FD001 fold estimates and compare maintenance costs under ADR 022."""

import argparse
import json
from time import perf_counter

import pandas as pd

from aeropredict.config import load_data_config
from aeropredict.maintenance.cost_predictions import (
    EXTENDED_CACHE,
    PREDICTION_META,
    build_cycle_cache,
    published_scores,
    save_json,
)

BUDGET_MINUTES = 90


def main() -> None:
    """Run or resume ADR 022 with the FD001 training-cycle caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "predictions", "simulate"), default="all")
    parser.add_argument("--budget-minutes", type=float, default=BUDGET_MINUTES)
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log this run's parameters, metrics, and output paths to local MLflow (ADR 024)",
    )
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help="Optional MLflow tracking URI override when --mlflow is set",
    )
    args = parser.parse_args()
    if not 0 < args.budget_minutes <= BUDGET_MINUTES:
        parser.error("--budget-minutes must be positive and at most 90")
    started = perf_counter()
    data = load_data_config("FD001")
    out = data.metrics_dir()
    benchmark = json.loads((out / "benchmark_card.json").read_text(encoding="utf-8"))
    scores = published_scores(benchmark)
    if args.stage == "simulate":
        table = pd.read_csv(out / EXTENDED_CACHE, float_precision="round_trip")
        meta = json.loads((out / PREDICTION_META).read_text(encoding="utf-8"))
    else:
        table, meta = build_cycle_cache(data, started + args.budget_minutes * 60)
        meta["prediction_seconds"] = perf_counter() - started
        meta["budget_minutes"] = args.budget_minutes
        save_json(out / PREDICTION_META, meta)
    if args.stage != "predictions":
        from aeropredict.maintenance.cost_report import run_ranking

        run_ranking(table, scores, meta, out)
    if args.mlflow:
        from aeropredict.tracking.live import log_cost_ranking_run

        log_cost_ranking_run(
            metrics_dir=out,
            stage=args.stage,
            budget_minutes=args.budget_minutes,
            duration_seconds=perf_counter() - started,
            tracking_uri=args.mlflow_uri,
        )


if __name__ == "__main__":
    main()
