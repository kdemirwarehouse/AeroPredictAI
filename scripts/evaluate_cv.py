"""Evaluate baselines with repeated grouped CV and multi-cutoff validation (no NASA test)."""

import dataclasses
import logging

from aeropredict.config import PROTOCOLS, dataset_parser, load_data_config, load_training_config
from aeropredict.evaluation.cross_validation import run_cv
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Run the configured protocol on one NASA subset's official training engines."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, help="Override protocol.name in config")
    args = parser.parse_args()
    data = load_data_config(args.subset)
    config = load_training_config()
    if args.protocol:
        config = dataclasses.replace(
            config, protocol=dataclasses.replace(config.protocol, name=args.protocol)
        )
    configure_logging(data.metrics_dir() / "cv.jsonl")
    results = run_cv(data, config)
    logging.getLogger(__name__).info(
        "Completed CV",
        extra={"details": {"subset": data.subset, "protocol": config.protocol.name}},
    )
    print(results["summary"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
