"""Evaluate conformal prediction intervals on saved OOF predictions and select a method (ADR 011).

Reads ``cv_predictions`` only. Never opens the official NASA test and refits nothing.
"""

from aeropredict.config import dataset_parser, load_data_config
from aeropredict.evaluation.conformal_cv import run_conformal_cv
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Run the cross-conformal CV evaluation and print the selected method."""
    args = dataset_parser(__doc__).parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "conformal.jsonl")
    selection = run_conformal_cv(data)
    print("Selected method:", selection["selected"], "|", selection["reason"])
    for row in selection["candidates"]:
        print(row)


if __name__ == "__main__":
    main()
