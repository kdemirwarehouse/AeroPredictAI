"""Score the frozen conformal method once on the official NASA test endpoints (ADR 011).

Run only after the CV results and the selected method are committed. Refuses to run twice.
"""

from aeropredict.config import dataset_parser, load_data_config
from aeropredict.evaluation.conformal_test import run_conformal_test
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Score the official test endpoints; refuses to rerun without ``--force``."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="Score again despite existing output")
    args = parser.parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "conformal.jsonl")
    summary = run_conformal_test(data.metrics_dir(), force=args.force)
    for level, bands in summary["metrics"].items():
        row = bands["all"]
        print(
            f"{summary['method']} {level}%: coverage {row['coverage']:.3f}, "
            f"width {row['width']:.1f}, dangerous side {row['danger']:.3f}"
        )


if __name__ == "__main__":
    main()
