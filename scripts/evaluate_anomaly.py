"""Run the ADR 017 anomaly-detection experiments: health score (use 1) and OOD warning (use 2).

Only training files are read: no official test or label file of any subset is opened, and no
RUL model is refitted. FD003 and FD002 never enter a fit, a scaler, or a threshold. The
autoencoder runs only when torch is installed; otherwise only the Isolation Forest runs.

Needs ``artifacts/metrics/FD003/transfer_predictions.csv`` and ``transfer_clusters.csv`` (ADR 012)
and ``artifacts/models/FD001/day2_selected_conformal.json`` (ADR 016).
"""

import argparse
import json
import time

import pandas as pd

from aeropredict.anomaly.detectors import available_detectors
from aeropredict.config import load_data_config, load_training_config
from aeropredict.evaluation.anomaly import (
    clean,
    fit_full_detectors,
    health_experiment,
    main_question,
    ood_s1,
    protocol_points,
    rate_summary,
    score_points,
)
from aeropredict.evaluation.anomaly_report import health_markdown, ood_markdown
from aeropredict.evaluation.conformal import load_calibration
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Run both uses and write ``anomaly_health`` and ``anomaly_ood`` files for FD001."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="FD003", help="OOD scenario S2 subset")
    parser.add_argument("--far", default="FD002", help="OOD scenario S3 subset")
    parser.add_argument("--detectors", nargs="+", default=list(available_detectors()))
    args = parser.parse_args()
    config = load_training_config()
    source_data = load_data_config("FD001")
    target_data, far_data = load_data_config(args.target), load_data_config(args.far)
    out = source_data.metrics_dir()
    configure_logging(out / "anomaly.jsonl")
    threads = config.deep.num_threads
    started = time.perf_counter()
    timings: dict[str, float] = {}
    source = load_training_frame(source_data, config)
    target = load_training_frame(target_data, config)
    far = load_training_frame(far_data, config)

    tick = time.perf_counter()
    health, trajectories = health_experiment(source, config, args.detectors, threads)
    timings["health"] = time.perf_counter() - tick
    health["detector_names"] = list(args.detectors)
    (out / "anomaly_health.json").write_text(json.dumps(clean(health), indent=1), encoding="utf-8")
    (out / "anomaly_health.md").write_text(health_markdown(health), encoding="utf-8")
    trajectories.to_csv(out / "anomaly_health_trajectories.csv", index=False)
    print(f"health done in {timings['health']:.0f} s", flush=True)

    tick = time.perf_counter()
    s1_fits, s1 = ood_s1(source, config, args.detectors, threads)
    builder, fitted, fit_seconds = fit_full_detectors(source, config, args.detectors, threads)
    predictions = pd.read_csv(target_data.metrics_dir() / "transfer_predictions.csv")
    gru = predictions[predictions["model"] == "gru"].reset_index(drop=True)
    clusters = pd.read_csv(target_data.metrics_dir() / "transfer_clusters.csv")
    s2_points = gru.rename(columns={"cutoff_cycle": "cycle", "true_rul": "rul"})[
        ["repeat", "unit_id", "cycle", "rul"]
    ]
    s2 = score_points(builder, fitted, target, s2_points, "S2").merge(
        clusters[["unit_id", "cluster"]], on="unit_id", validate="many_to_one"
    )
    s3_points = protocol_points(far, config)[["repeat", "unit_id", "cycle", "rul"]]
    s3 = score_points(builder, fitted, far, s3_points, "S3")
    timings["ood"] = time.perf_counter() - tick

    scenarios: dict[str, dict] = {}
    for name in args.detectors:
        for label, frame in (
            ("S1 FD001 validation", s1),
            ("S2 FD003 all", s2),
            ("S2-A FD003 cluster A", s2[s2["cluster"] == "A"]),
            ("S2-B FD003 cluster B", s2[s2["cluster"] == "B"]),
            ("S3 FD002 raw", s3),
        ):
            part = frame[frame["detector"] == name]
            scenarios.setdefault(label, {})[name] = rate_summary(
                part["unit_id"], part["warn"], part["rul"]
            )
    calibration, method = load_calibration(
        source_data.models_dir() / "day2_selected_conformal.json"
    )
    question, points = main_question(
        s2,
        gru,
        clusters,
        calibration,
        method,
    )
    thresholds = {
        name: {"threshold": d.reference.threshold, "fit_windows": len(d.reference.sorted_scores)}
        for name, d in fitted.items()
    }
    ood = {
        "detectors": {
            name: {"s1_fits": s1_fits[name], "full_fit": thresholds[name]}
            for name in args.detectors
        },
        "full_fit_seconds": fit_seconds,
        "scenarios": scenarios,
        "main_question": question,
    }
    (out / "anomaly_ood.json").write_text(json.dumps(clean(ood), indent=1), encoding="utf-8")
    (out / "anomaly_ood.md").write_text(ood_markdown(ood), encoding="utf-8")
    pd.concat([s1.assign(cluster=None), s2, s3.assign(cluster=None)]).to_csv(
        out / "anomaly_ood_points.csv", index=False
    )
    pd.concat(
        [frame.assign(detector=name) for name, frame in points.items()], ignore_index=True
    ).to_csv(out / "anomaly_ood_fd003_gru.csv", index=False)
    timings["total"] = time.perf_counter() - started
    (out / "anomaly_timings.json").write_text(json.dumps(clean(timings)), encoding="utf-8")
    print("timings (s):", {k: round(v) for k, v in timings.items()})
    print("Wrote", out / "anomaly_health.json", out / "anomaly_ood.json")


if __name__ == "__main__":
    main()
