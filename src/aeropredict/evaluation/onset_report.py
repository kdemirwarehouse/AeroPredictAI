"""ADR 019 reports: the pre-analysis of the onset caps and the fixed-versus-onset comparison.

The pre-analysis runs the onset detector on the fitting engines of every CV fold and trains no
RUL model. The comparison reads saved ``cv_predictions`` only. No official test file is read.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aeropredict.anomaly.onset import CAP_RANGE, FALLBACK_CAP, fitting_health_scores, onset_caps
from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import SUBSETS, load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.cross_validation import protocol_folds

HIST_EDGES = tuple(range(80, 201, 10))  # bins [80, 90), ..., [190, 200]
CAPS_FILE = "onset_caps_preanalysis.csv"
EXAMPLES_FILE = "onset_example_trajectories.csv"


def _training_frame(data: DataConfig, config: TrainingConfig) -> pd.DataFrame:
    """Labelled official training engines (the test files are never opened)."""
    raw = load_observations(raw_paths(data.raw_dir, data.subset)[0])
    validate_observations(raw, SUBSETS[data.subset][0])
    return add_training_rul(raw, config.rul_cap)


def collect_caps(train: pd.DataFrame, config: TrainingConfig) -> tuple[pd.DataFrame, float]:
    """Caps of every (repeat, fold, fitting engine) and the total detector time in seconds."""
    tables, started = [], time.perf_counter()
    for fold in protocol_folds(train, config):
        caps = onset_caps(fold.fitting, config)
        tables.append(caps.assign(repeat=fold.repeat, fold=fold.fold))
    return pd.concat(tables, ignore_index=True), time.perf_counter() - started


def example_trajectories(train: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    """Health scores, onset, and caps of the fitting engines of repeat 0, fold 0 (for figures)."""
    fold = next(iter(protocol_folds(train, config)))
    scores = fitting_health_scores(fold.fitting, config)
    caps = onset_caps(fold.fitting, config)
    merged = scores.merge(caps, on="unit_id", how="left")
    return merged.assign(repeat=fold.repeat, fold=fold.fold)


def _quantiles(values: pd.Series) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p10": float(values.quantile(0.10)),
        "p90": float(values.quantile(0.90)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize_caps(caps: pd.DataFrame) -> dict:
    """Distribution of the caps, how often the rules fired, and links to lifetime (ADR 019)."""
    low, high = CAP_RANGE
    cap = caps["cap"]
    counts, _ = np.histogram(cap[caps["alarmed"]], bins=[*HIST_EDGES[:-1], HIST_EDGES[-1] + 1e-9])
    per_engine = caps.groupby("unit_id").agg(
        lifetime=("lifetime", "first"), mean_cap=("cap", "mean"), cap_std=("cap", "std")
    )
    pooled = spearmanr(caps["lifetime"], cap)
    engine = spearmanr(per_engine["lifetime"], per_engine["mean_cap"])
    alarmed = caps[caps["alarmed"]]
    return {
        "rows": int(len(caps)),
        "folds": int(caps.groupby(["repeat", "fold"]).ngroups),
        "engines": int(caps["unit_id"].nunique()),
        "never_alarmed": int((~caps["alarmed"]).sum()),
        "clipped_low": int((alarmed["onset_rul"] < low).sum()),
        "clipped_high": int((alarmed["onset_rul"] > high).sum()),
        "inside_range": int(alarmed["onset_rul"].between(low, high).sum()),
        "cap_below_125": int((cap < FALLBACK_CAP).sum()),
        "cap_equal_125": int((cap == FALLBACK_CAP).sum()),
        "cap_above_125": int((cap > FALLBACK_CAP).sum()),
        "histogram_edges": list(HIST_EDGES),
        "histogram_counts_alarmed": [int(c) for c in counts],
        "cap": _quantiles(cap),
        "cap_minus_125": _quantiles(cap - FALLBACK_CAP),
        "onset_rul_unclipped": _quantiles(alarmed["onset_rul"].astype(float)),
        "spearman_cap_vs_lifetime": {
            "rows": [float(pooled.statistic), float(pooled.pvalue)],
            "engine_mean_cap": [float(engine.statistic), float(engine.pvalue)],
        },
        "cap_std_across_folds_mean": float(per_engine["cap_std"].mean()),
        "onset_cycle": _quantiles(alarmed["onset_cycle"].astype(float)),
        "lifetime": _quantiles(per_engine["lifetime"].astype(float)),
    }


def render_preanalysis(summary: dict, seconds: float) -> str:
    """Markdown of the pre-analysis for ADR 019."""
    s = summary
    rows = s["rows"]
    lines = [
        "# ADR 019 pre-analysis: engine caps from onset",
        "",
        f"{s['folds']} folds × fitting engines = {rows} (fold, engine) caps over {s['engines']} "
        f"engines; the onset detector took {seconds:.0f} s in total. No RUL model was trained.",
        "",
        f"- Never alarmed (cap {FALLBACK_CAP}): {s['never_alarmed']} ({s['never_alarmed'] / rows:.1%})",
        f"- Onset RUL below {CAP_RANGE[0]}, clipped up to {CAP_RANGE[0]}: {s['clipped_low']} "
        f"({s['clipped_low'] / rows:.1%})",
        f"- Onset RUL above {CAP_RANGE[1]}, clipped down to {CAP_RANGE[1]}: {s['clipped_high']} "
        f"({s['clipped_high'] / rows:.1%})",
        f"- Inside [{CAP_RANGE[0]}, {CAP_RANGE[1]}]: {s['inside_range']} "
        f"({s['inside_range'] / rows:.1%})",
        f"- Cap below / equal to / above {FALLBACK_CAP}: {s['cap_below_125']} / "
        f"{s['cap_equal_125']} / {s['cap_above_125']}",
        "",
        "| Quantity | mean | median | 10th | 90th | min | max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("cap", "cap"),
        (f"cap − {FALLBACK_CAP}", "cap_minus_125"),
        ("onset RUL before clipping (alarmed)", "onset_rul_unclipped"),
        ("onset cycle (alarmed)", "onset_cycle"),
        ("engine lifetime", "lifetime"),
    ):
        q = s[key]
        lines.append(
            f"| {label} | {q['mean']:.1f} | {q['median']:.1f} | {q['p10']:.1f} | {q['p90']:.1f} "
            f"| {q['min']:.0f} | {q['max']:.0f} |"
        )
    rho, p = s["spearman_cap_vs_lifetime"]["rows"]
    rho_e, p_e = s["spearman_cap_vs_lifetime"]["engine_mean_cap"]
    lines += [
        "",
        f"Spearman, cap against lifetime: {rho:.3f} (p = {p:.1e}) over all rows; "
        f"{rho_e:.3f} (p = {p_e:.1e}) on each engine's mean cap over folds. "
        f"Mean per-engine standard deviation of the cap across folds: "
        f"{s['cap_std_across_folds_mean']:.1f} cycles.",
        "",
        "Histogram of the caps of alarmed engines (bin start, count):",
        "",
        "| " + " | ".join(str(e) for e in s["histogram_edges"][:-1]) + " |",
        "| " + " | ".join("---:" for _ in s["histogram_edges"][:-1]) + " |",
        "| " + " | ".join(str(c) for c in s["histogram_counts_alarmed"]) + " |",
    ]
    return "\n".join(lines) + "\n"


def run_preanalysis(data: DataConfig, config: TrainingConfig) -> dict:
    """Compute and write the pre-analysis files into the subset's metrics directory."""
    train = _training_frame(data, config)
    caps, seconds = collect_caps(train, config)
    summary = summarize_caps(caps)
    output = data.metrics_dir()
    output.mkdir(parents=True, exist_ok=True)
    caps.to_csv(output / CAPS_FILE, index=False)
    example_trajectories(train, config).to_csv(output / EXAMPLES_FILE, index=False)
    payload = {"summary": summary, "seconds": seconds}
    (output / "onset_caps_preanalysis.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (output / "onset_caps_preanalysis.md").write_text(
        render_preanalysis(summary, seconds), encoding="utf-8"
    )
    return payload


def metrics_path(data: DataConfig, name: str) -> Path:
    """Path of an ADR 019 output file."""
    return data.metrics_dir() / name
