"""Summarise the saved zero-shot results: errors, intervals, and health-index quality."""

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.zeroshot.report import write_report


def main() -> None:
    """Write ``zeroshot_report.json`` (reads saved predictions only; no foundation model)."""
    args = dataset_parser(__doc__).parse_args()
    print(write_report(load_data_config(args.subset), load_training_config()))


if __name__ == "__main__":
    main()
