"""Diagnostic only (ADR 012): how much of the transfer error comes from one shifted sensor?

The sensor is set to its source mean (a standardised value of 0) in the target engines at
prediction time. Models, the sensor set, and the headline transfer card are not changed.
Reads training engines only; the target's official test is never opened.
"""

import argparse
import json

import numpy as np
import pandas as pd

from aeropredict.config import load_data_config, load_training_config
from aeropredict.evaluation.transfer import (
    bundle_predictor,
    deep_predictor,
    final_epochs,
    load_training_frame,
)
from aeropredict.evaluation.transfer_card import family_rows, rmse


def main() -> None:
    """Score GRU and MLP with and without the neutralised sensor on the same cutoffs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="FD001")
    parser.add_argument("--target", default="FD003")
    parser.add_argument("--sensor", default="sensor_6")
    parser.add_argument("--families", nargs="+", default=["gru", "mlp"])
    args = parser.parse_args()
    source_data, target_data = load_data_config(args.source), load_data_config(args.target)
    config = load_training_config()
    source = load_training_frame(source_data, config)
    target = load_training_frame(target_data, config)
    cards = pd.read_csv(target_data.metrics_dir() / "transfer_predictions.csv")
    clusters = pd.read_csv(target_data.metrics_dir() / "transfer_clusters.csv")
    neutral = target.assign(**{args.sensor: float(source[args.sensor].mean())})
    result = {"sensor": args.sensor, "families": {}}
    for family in args.families:
        if family == "gru":
            predictor = bundle_predictor(family, source_data.models_dir() / "day2_selected.pt")
        else:
            epochs = final_epochs(source_data.metrics_dir() / "selection.json", family)
            predictor = deep_predictor(family, source, config, epochs)
        saved = family_rows(cards, family)
        saved = saved[saved["true_rul"] <= config.protocol.selection_max_rul]
        row_index = (
            target.reset_index()
            .set_index(["unit_id", "cycle"])["index"]
            .loc[list(zip(saved["unit_id"], saved["cutoff_cycle"], strict=True))]
            .to_numpy()
        )
        estimates = {
            "as_in_card": saved["predicted_rul"].to_numpy(),
            "sensor_neutralised": predictor.predict(neutral).loc[row_index].to_numpy(),
        }
        # The card's predictions must be reproduced exactly before the comparison means anything.
        check = np.abs(
            predictor.predict(target).loc[row_index].to_numpy() - estimates["as_in_card"]
        )
        entry = {"reproduces_card_max_abs": float(check.max())}
        group = saved["unit_id"].map(clusters.set_index("unit_id")["cluster"]).to_numpy()
        for name, estimate in estimates.items():
            error = estimate - saved["true_rul"].to_numpy()
            entry[name] = {
                "rmse": rmse(error),
                "bias": float(error.mean()),
                **{f"rmse_cluster_{c}": rmse(error[group == c]) for c in ("A", "B")},
                **{f"bias_cluster_{c}": float(error[group == c].mean()) for c in ("A", "B")},
            }
        result["families"][family] = entry
        print(family, json.dumps(entry, indent=1))
    out = target_data.metrics_dir() / "transfer_sensor_diagnosis.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
