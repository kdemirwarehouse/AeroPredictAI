"""Evaluate conformal prediction intervals on saved OOF predictions and select methods.

ADR 011 (M1 to M3) and ADR 016 (M3b, M4, M4a against M1) are both evaluated; the v2 selection is
written last, so ``day2_selected_conformal.json`` carries the ADR 016 method.

Reads ``cv_predictions`` only. Never opens the official NASA test and refits nothing.
"""

from time import perf_counter

from aeropredict.config import dataset_parser, load_data_config
from aeropredict.evaluation.conformal_cv import run_conformal_cv, run_conformal_v2_cv
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Run the cross-conformal CV evaluation and print the selected method."""
    parser = dataset_parser(__doc__)
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log this run's parameters, metrics, and output paths to local MLflow (ADR 024)",
    )
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help="Optional MLflow tracking URI override when --mlflow is set",
    )
    args = parser.parse_args()
    data = load_data_config(args.subset)
    configure_logging(data.metrics_dir() / "conformal.jsonl")
    started = perf_counter()
    selection = run_conformal_cv(data)
    print("Selected method:", selection["selected"], "|", selection["reason"])
    for row in selection["candidates"]:
        print(row)
    selection_v2 = run_conformal_v2_cv(data)
    print("v2 selected method:", selection_v2["selected"], "|", selection_v2["reason"])
    for row in selection_v2["candidates"]:
        print(row)
    if args.mlflow:
        from aeropredict.tracking.live import log_conformal_run

        log_conformal_run(
            data=data,
            selection_v1=selection,
            selection_v2=selection_v2,
            duration_seconds=perf_counter() - started,
            tracking_uri=args.mlflow_uri,
        )


if __name__ == "__main__":
    main()
