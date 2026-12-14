"""Explain ADR 020 maintenance decisions using only trusted saved weights and training data."""

import argparse
from importlib.metadata import PackageNotFoundError, version

from aeropredict.config import load_data_config, load_training_config
from aeropredict.explain.decision_report import write_reports
from aeropredict.explain.decision_study import BUDGET_MINUTES, run_study


def main():
    """Run the registered evaluation and write portable explanations and example cards."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--budget-minutes",
        type=float,
        default=BUDGET_MINUTES,
        help="shorten the maximum wall time on a resumed run",
    )
    args = parser.parse_args()
    if not 0 < args.budget_minutes <= BUDGET_MINUTES:
        parser.error(f"--budget-minutes must be positive and at most {BUDGET_MINUTES:g}")
    try:
        version("shap")
        import torch
    except (PackageNotFoundError, ImportError):
        parser.error("install the optional extras with python -m pip install -e '.[xai,dl]'")
    torch.set_num_threads(2)
    summary, cards = run_study(load_training_config(), args.budget_minutes)
    print(*write_reports(load_data_config("FD001"), summary, cards), sep="\n")
    if "FD001 gru" not in summary["families"]:
        parser.exit(1, "FD001 GRU explanations did not complete; see the summary.\n")


if __name__ == "__main__":
    main()
