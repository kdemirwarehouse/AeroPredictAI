"""Evaluate baselines with repeated grouped CV and multi-cutoff validation (no NASA test)."""

import dataclasses
import logging
from pathlib import Path
from time import perf_counter

from aeropredict.config import (
    PROTOCOLS,
    TrainingConfig,
    dataset_parser,
    load_data_config,
    load_training_config,
)
from aeropredict.evaluation.benchmark import make_benchmark_card
from aeropredict.evaluation.cross_validation import (
    DEEP_MODELS,
    LABEL_CAPS,
    ONSET_MODELS,
    OPERATING_CONDITIONS,
    ZS2_MODELS,
    ZS_MODELS,
    run_cv,
)
from aeropredict.models.baseline import MODEL_NAMES
from aeropredict.utils.logger import configure_logging


def _write_card(directory: Path, config: TrainingConfig) -> tuple[Path, ...]:
    """Build the benchmark card from the saved predictions and report where it went."""
    paths = make_benchmark_card(directory, config.protocol, config.seed)
    print("Benchmark card:", *paths)
    return tuple(paths)


def main() -> None:
    """Run the configured protocol on one NASA subset's official training engines."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, help="Override protocol.name in config")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=(*MODEL_NAMES, *DEEP_MODELS, *ZS_MODELS, *ZS2_MODELS),
        default=list(MODEL_NAMES),
        help="Models to run (default: the baselines). Results are merged into saved tables.",
    )
    parser.add_argument(
        "--operating-conditions",
        choices=OPERATING_CONDITIONS,
        default="raw",
        help="normalized z-scores sensors within KMeans flight conditions (ADR 015, FD002/FD004)",
    )
    parser.add_argument(
        "--label-cap",
        choices=LABEL_CAPS,
        default="fixed",
        help="onset trains xgboost (temporal), mlp, and gru on engine-specific caps (ADR 019)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a single repeat (5 folds); only for deep models",
    )
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="Rebuild the benchmark card from saved cv_predictions without rerunning CV",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log this run's parameters, metrics, and artifact paths to local MLflow (ADR 024)",
    )
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help="Optional MLflow tracking URI override when --mlflow is set",
    )
    args = parser.parse_args()
    if args.quick and set(args.models) - set(DEEP_MODELS) - set(ZS_MODELS) - set(ZS2_MODELS):
        parser.error("--quick would overwrite full baseline results; use it with deep models only")
    if args.label_cap == "onset" and set(args.models) - set(ONSET_MODELS):
        parser.error(f"--label-cap onset supports --models {' '.join(ONSET_MODELS)} only")
    data = load_data_config(args.subset)
    config = load_training_config()
    if args.quick:
        config = dataclasses.replace(
            config, protocol=dataclasses.replace(config.protocol, n_repeats=1)
        )
    if args.protocol:
        config = dataclasses.replace(
            config, protocol=dataclasses.replace(config.protocol, name=args.protocol)
        )
    configure_logging(data.metrics_dir() / "cv.jsonl")
    started = perf_counter()
    if args.card_only:
        card_paths = _write_card(data.metrics_dir(), config)
        if args.mlflow:
            from aeropredict.tracking.live import log_cv_run

            log_cv_run(
                data=data,
                config=config,
                models=args.models,
                operating_conditions=args.operating_conditions,
                label_cap=args.label_cap,
                results=None,
                duration_seconds=perf_counter() - started,
                card_paths=card_paths,
                tracking_uri=args.mlflow_uri,
            )
        return
    results = run_cv(data, config, args.models, args.operating_conditions, args.label_cap)
    logging.getLogger(__name__).info(
        "Completed CV",
        extra={"details": {"subset": data.subset, "protocol": config.protocol.name}},
    )
    print(results["summary"].round(3).to_string(index=False))
    card_paths: tuple[Path, ...] = ()
    if config.protocol.name == "repeated_group_cv":
        card_paths = _write_card(data.metrics_dir(), config)
    if args.mlflow:
        from aeropredict.tracking.live import log_cv_run

        log_cv_run(
            data=data,
            config=config,
            models=args.models,
            operating_conditions=args.operating_conditions,
            label_cap=args.label_cap,
            results=results,
            duration_seconds=perf_counter() - started,
            card_paths=card_paths,
            tracking_uri=args.mlflow_uri,
        )


if __name__ == "__main__":
    main()
