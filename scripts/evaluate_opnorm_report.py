"""Compare raw and operating-condition-normalized CV results (ADR 015; saved predictions only)."""

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.evaluation.opnorm import write_report


def main() -> None:
    """Write ``opnorm_report.json`` for one subset (reads saved predictions only)."""
    args = dataset_parser(__doc__).parse_args()
    config = load_training_config()
    print(write_report(load_data_config(args.subset), config.protocol, config.seed))


if __name__ == "__main__":
    main()
