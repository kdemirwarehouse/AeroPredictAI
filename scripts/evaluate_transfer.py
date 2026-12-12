"""Fit models on one subset and score another subset's training engines (ADR 012).

Example: ``python scripts/evaluate_transfer.py --source FD001 --target FD003``. Sensor selection
and scaling come from the source and are never refitted. The target's official test and label
files are never opened. The in-domain reference must exist first
(``python scripts/evaluate_cv.py --subset FD003 --models xgboost mlp gru lstm``).
"""

import argparse
import json
from pathlib import Path

from aeropredict.config import load_data_config, load_training_config
from aeropredict.evaluation.transfer import (
    DEEP,
    FAMILIES,
    baseline_predictor,
    bundle_predictor,
    deep_predictor,
    final_epochs,
    infer_failure_clusters,
    load_training_frame,
    sensor_shift_report,
    transfer_predictions,
)
from aeropredict.evaluation.transfer_card import make_transfer_card
from aeropredict.features.engineering import EngineFeatures
from aeropredict.utils.logger import configure_logging

BUNDLE = "day2_selected.pt"


def source_conformal_reference(directory: Path) -> dict | None:
    """Coverage of the GRU M1 intervals in the source subset's CV, for context."""
    path = directory / "conformal_cv.json"
    if not path.is_file():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]["gru"]
    return {
        f"{round(r['level'] * 100)}": {"coverage": r["coverage"], "danger": r["danger"]}
        for r in rows
        if r["method"] == "m1_symmetric" and r["band"] == "le150"
    }


def main() -> None:
    """Run the transfer experiment, or only rebuild the card with ``--card-only``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="FD001")
    parser.add_argument("--target", default="FD003")
    parser.add_argument("--families", nargs="+", choices=tuple(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--card-only", action="store_true", help="Rebuild the card, no refit")
    args = parser.parse_args()
    source_data, target_data = load_data_config(args.source), load_data_config(args.target)
    config = load_training_config()
    out = target_data.metrics_dir()
    out.mkdir(parents=True, exist_ok=True)
    configure_logging(out / "transfer.jsonl")
    source = load_training_frame(source_data, config)
    target = load_training_frame(target_data, config)
    sensors = EngineFeatures(config, "snapshot").fit(source).sensors_
    if not args.card_only:
        predictors = {}
        for family in args.families:
            if family == "gru" and (source_data.models_dir() / BUNDLE).is_file():
                predictors[family] = bundle_predictor(family, source_data.models_dir() / BUNDLE)
            elif family in DEEP:
                epochs = final_epochs(source_data.metrics_dir() / "selection.json", family)
                predictors[family] = deep_predictor(family, source, config, epochs)
            else:
                predictors[family] = baseline_predictor(family, source, config)
            print("Fitted", family)
        transfer_predictions(target, config, predictors).to_csv(
            out / "transfer_predictions.csv", index=False
        )
        sensor_shift_report(source, target, sensors).to_csv(
            out / "transfer_sensor_shift.csv", index=False
        )
    clusters = infer_failure_clusters(target, sensors)
    clusters[0].to_csv(out / "transfer_clusters.csv", index=False)
    paths = make_transfer_card(
        out,
        target_data.metrics_dir(),
        args.families,
        config.protocol,
        config.seed,
        args.source,
        args.target,
        clusters,
        source_data.models_dir() / "day2_selected_conformal.json",
        source_conformal_reference(source_data.metrics_dir()),
    )
    print("Transfer card:", *paths)


if __name__ == "__main__":
    main()
