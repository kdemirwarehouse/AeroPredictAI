"""Score the selected conformal method once on the official test endpoints (ADR 011).

The calibration uses all GRU out-of-fold residuals; the method comes from
``conformal_selection.json`` and is never changed after seeing the test result.
"""

import json
from pathlib import Path

import pandas as pd

from aeropredict.evaluation.conformal import (
    LEVELS,
    interval_metrics,
    make_calibration,
    predict_bounds,
)
from aeropredict.evaluation.conformal_cv import (
    CANDIDATES,
    SELECTION_FILE,
    candidate_oof,
    load_oof,
)

TEST_PREDICTIONS = "day2_official_test_predictions.csv"
RESULT_FILE = "day3_conformal_test.json"
INTERVALS_FILE = "day3_conformal_test_intervals.csv"


def score_endpoints(
    endpoints: pd.DataFrame, calibration, method: str, levels: tuple[float, ...] = LEVELS
) -> tuple[pd.DataFrame, dict]:
    """Attach intervals to endpoint rows and score them, keeping each row's own truth.

    ``endpoints`` needs ``unit_id``, ``rul`` (NASA terminal label), and ``predicted_rul`` in one
    frame, so predictions and labels can never be misaligned.
    """
    if endpoints["unit_id"].duplicated().any():
        raise ValueError("Endpoints must have one row per engine")
    frame = endpoints.reset_index(drop=True).copy()
    metrics = {}
    for level in levels:
        lower, upper = predict_bounds(calibration, method, level, frame["predicted_rul"].to_numpy())
        tag = f"{round(level * 100)}"
        frame[f"lower_{tag}"], frame[f"upper_{tag}"] = lower, upper
        metrics[tag] = interval_metrics(frame["rul"].to_numpy(), lower, upper)
    return frame, metrics


def run_conformal_test(
    directory: Path, force: bool = False, expected_endpoints: int = 100, model: str = "gru"
) -> dict:
    """Run the one-time official scoring; refuse to repeat it without ``force``."""
    result_path = directory / RESULT_FILE
    if result_path.exists() and not force:
        raise FileExistsError(
            "The conformal official test was already scored; pass --force to redo"
        )
    selection = json.loads((directory / SELECTION_FILE).read_text(encoding="utf-8"))
    method = selection["selected"]
    oof = candidate_oof(load_oof(directory), CANDIDATES[model])
    calibration = make_calibration(oof["predicted_rul"], oof["true_rul"], oof["unit_id"].to_numpy())
    predictions = pd.read_csv(directory / TEST_PREDICTIONS)
    endpoints = predictions[predictions["model"] == model].reset_index(drop=True)
    if len(endpoints) != expected_endpoints:
        raise ValueError(f"Expected {expected_endpoints} {model} endpoints, found {len(endpoints)}")
    frame, metrics = score_endpoints(endpoints, calibration, method)
    keep = ["unit_id", "cycle", "rul", "predicted_rul"] + [
        c for c in frame if c.startswith(("lower_", "upper_"))
    ]
    frame[keep].to_csv(directory / INTERVALS_FILE, index=False)
    summary = {
        "method": method,
        "model": model,
        "endpoints": len(frame),
        "calibration_cutoffs": len(calibration),
        "calibration_engine_weight": float(calibration.weight.sum()),
        "levels": list(LEVELS),
        "metrics": metrics,
        "note": (
            "Calibration residuals come from fold models; test predictions come from the "
            "three-seed model fitted on all 100 engines, so intervals may be conservative."
        ),
    }
    result_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
