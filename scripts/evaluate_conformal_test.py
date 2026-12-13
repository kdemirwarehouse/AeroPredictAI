"""Score the frozen conformal method once on the official NASA test endpoints.

Without ``--method`` this is the ADR 011 scoring (already done). With ``--method`` it is the one
ADR 016 scoring: the method must equal the one in ``conformal_v2_selection.json`` and the run is
refused when that file keeps M1. Run only after the CV results and the selection are committed,
and add a row to docs/TEST_LEDGER.md. Refuses to run twice without ``--force``.
"""

from aeropredict.config import dataset_parser, load_data_config
from aeropredict.evaluation.conformal_test import run_conformal_test, run_conformal_v2_test
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Score the official test endpoints; refuses to rerun without ``--force``."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="Score again despite existing output")
    parser.add_argument("--method", help="ADR 016 method to score (must be the selected one)")
    args = parser.parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "conformal.jsonl")
    if args.method:
        summary = run_conformal_v2_test(data.metrics_dir(), args.method, force=args.force)
    else:
        summary = run_conformal_test(data.metrics_dir(), force=args.force)
    for level, bands in summary["metrics"].items():
        row = bands["all"]
        print(
            f"{summary['method']} {level}%: coverage {row['coverage']:.3f}, "
            f"width {row['width']:.1f}, dangerous side {row['danger']:.3f}"
        )


if __name__ == "__main__":
    main()
