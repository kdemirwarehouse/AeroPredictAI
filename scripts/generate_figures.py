"""Regenerate exploratory and baseline figures from local data and results."""

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.evaluation.diagnostics import generate_evaluation_figures
from aeropredict.evaluation.exploration import generate_eda


def main() -> None:
    """Create both sets of figures, or run one analysis independently."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--stage", choices=("all", "eda", "evaluation"), default="all")
    args = parser.parse_args()
    data = load_data_config(args.subset)
    if args.stage in ("eda", "all"):
        generate_eda(data, load_training_config())
    if args.stage in ("evaluation", "all"):
        generate_evaluation_figures(data)


if __name__ == "__main__":
    main()
