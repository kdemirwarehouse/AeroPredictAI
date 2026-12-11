"""Evaluate baselines with repeated grouped CV and multi-cutoff validation (no NASA test)."""

import dataclasses
import logging
from pathlib import Path

from aeropredict.config import (
    PROTOCOLS,
    TrainingConfig,
    dataset_parser,
    load_data_config,
    load_training_config,
)
from aeropredict.evaluation.benchmark import make_benchmark_card
from aeropredict.evaluation.cross_validation import run_cv
from aeropredict.utils.logger import configure_logging


def _write_card(directory: Path, config: TrainingConfig) -> None:
    """Build the benchmark card from the saved predictions and report where it went."""
    paths = make_benchmark_card(directory, config.protocol, config.seed)
    print("Benchmark card:", *paths)


def main() -> None:
    """Run the configured protocol on one NASA subset's official training engines."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, help="Override protocol.name in config")
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="Rebuild the benchmark card from saved cv_predictions without rerunning CV",
    )
    args = parser.parse_args()
    data = load_data_config(args.subset)
    config = load_training_config()
    if args.protocol:
        config = dataclasses.replace(
            config, protocol=dataclasses.replace(config.protocol, name=args.protocol)
        )
    configure_logging(data.metrics_dir() / "cv.jsonl")
    if args.card_only:
        _write_card(data.metrics_dir(), config)
        return
    results = run_cv(data, config)
    logging.getLogger(__name__).info(
        "Completed CV",
        extra={"details": {"subset": data.subset, "protocol": config.protocol.name}},
    )
    print(results["summary"].round(3).to_string(index=False))
    if config.protocol.name == "repeated_group_cv":
        _write_card(data.metrics_dir(), config)


if __name__ == "__main__":
    main()
