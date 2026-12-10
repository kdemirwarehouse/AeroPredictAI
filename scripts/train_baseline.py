"""Run the baseline experiment and publish model and metric artifacts."""

import logging

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.models.experiment import run_experiment
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Execute the configured baseline on one NASA subset."""
    args = dataset_parser(__doc__).parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "training.jsonl")
    summary = run_experiment(data, load_training_config())
    logging.getLogger(__name__).info(
        "Completed baseline",
        extra={"details": {"subset": data.subset, "winner": summary["winner"]["model"]}},
    )


if __name__ == "__main__":
    main()
