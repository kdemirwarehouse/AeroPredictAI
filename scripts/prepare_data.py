"""Audit the raw dataset and produce validated tabular derivatives."""

import logging

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.data.preprocessing import prepare_dataset
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Prepare one C-MAPSS subset."""
    args = dataset_parser(__doc__).parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "validation.jsonl")
    try:
        prepare_dataset(data, load_training_config())
    except (OSError, ValueError):
        logging.getLogger(__name__).exception("Dataset preparation failed")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
