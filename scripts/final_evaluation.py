"""Refit the frozen selection and score the official NASA test endpoints once (Day 2)."""

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.evaluation.final import run_final
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Run the final refit and official scoring; refuses to rerun without ``--force``."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="Score again despite existing output")
    args = parser.parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "final.jsonl")
    summary = run_final(data, load_training_config(), force=args.force)
    print(
        "Selected:",
        summary["selected"],
        "| reload gap:",
        summary["bundle_reload_max_abs_difference"],
    )


if __name__ == "__main__":
    main()
