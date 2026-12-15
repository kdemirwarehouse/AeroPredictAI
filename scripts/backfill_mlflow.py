"""Backfill saved ADR 006-023 experiment summaries into local MLflow (ADR 024).

Reads existing JSON/CSV files under ``artifacts/metrics/`` only. Never reruns
experiments, trains models, or opens any official NASA test file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aeropredict.tracking.backfill import run_backfill
from aeropredict.tracking.mlflow_utils import default_tracking_uri


def main() -> None:
    """Run the idempotent historical MLflow backfill and verify zero-diff parity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help=f"MLflow tracking URI (default: {default_tracking_uri()})",
    )
    parser.add_argument(
        "--metrics-root",
        type=Path,
        default=None,
        help="Override artifacts/metrics root directory",
    )
    args = parser.parse_args()
    report = run_backfill(metrics_root=args.metrics_root, tracking_uri=args.tracking_uri)

    print(
        f"Experiments backfilled: {report.experiments_processed} | "
        f"Runs created: {report.runs_created} | "
        f"Runs reused: {report.runs_reused} | "
        f"Metrics verified (diff=0): {report.metrics_verified}"
    )
    for name, counts in report.experiment_counts.items():
        print(
            f"  - {name}: total={counts['total_runs']} "
            f"(created={counts['created']}, reused={counts['reused']})"
        )
    if report.skipped:
        print(f"Skipped experiments ({len(report.skipped)}):")
        for item in report.skipped:
            print(f"  - {item.experiment_name} ({item.adr}, {item.subset}): {item.reason}")
    if report.mismatches:
        print(f"VERIFICATION FAILED ({len(report.mismatches)} mismatches):", file=sys.stderr)
        for msg in report.mismatches[:20]:
            print(f"  * {msg}", file=sys.stderr)
        sys.exit(1)
    print("Verification passed: all logged metrics match source files with 0 difference.")


if __name__ == "__main__":
    main()
