"""Freeze the Day 2 model selection from CV results. Never reads the official test files."""

from aeropredict.config import dataset_parser, load_data_config
from aeropredict.evaluation.selection import write_selection


def main() -> None:
    """Write ``selection.json`` next to the benchmark card and print the outcome."""
    args = dataset_parser(__doc__).parse_args()
    directory = load_data_config(args.subset).metrics_dir()
    selection = write_selection(
        directory / "benchmark_card.json",
        directory / "cv_metrics.csv",
        directory / "selection.json",
    )
    print("Selected:", selection["selected"])
    print("Equal to best:", selection["equal_to_best"])
    for step in selection["steps"]:
        print(" ", step)


if __name__ == "__main__":
    main()
