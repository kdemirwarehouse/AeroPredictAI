"""Plot ADR 023 decision evidence and evaluation comparisons."""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from aeropredict.config import DataConfig, load_training_config
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.explain.decision_study import SUMMARY
from aeropredict.explain.decisions import WINDOW, causal_history
from aeropredict.maintenance.predictions import CACHE_NAME


def _card(data: DataConfig, record: dict) -> Path:
    unit, cycle, family = (record[key] for key in ("unit_id", "cycle", "model"))
    measurements = load_training_frame(data, load_training_config())
    recent = causal_history(measurements, unit, cycle).tail(WINDOW)
    estimates = pd.read_csv(data.metrics_dir() / CACHE_NAME)
    past = causal_history(estimates, unit, cycle)
    drivers = record["drivers"]
    fig, axes = plt.subplots(
        1 + len(drivers),
        1,
        figsize=(8.2, 3.4 + 1.16 * len(drivers)),
        gridspec_kw={"height_ratios": [2.25, *([1] * len(drivers))]},
        layout="constrained",
        squeeze=False,
    )
    top = axes[0, 0]
    top.plot(past["cycle"], past[f"pred_{family}"], color=PALETTE[1], label="Predicted RUL")
    top.axhline(
        record["threshold"]["value"], linestyle="--", color=PALETTE[2], label="P2 threshold"
    )
    top.scatter(cycle, record["predicted_rul"], s=50, color=PALETTE[2], zorder=5, label="Decision")
    top.set(
        title=f"{data.subset} engine {unit} · {family.upper()} decision at cycle {cycle}",
        xlabel="Engine cycle",
        ylabel="RUL (cycles)",
    )
    top.legend(loc="upper right", frameon=False, ncol=3)
    top.grid(axis="y")
    for index, (axis, driver) in enumerate(zip(axes[1:, 0], drivers, strict=True)):
        sensor = driver["sensor"]
        axis.plot(recent["cycle"], recent[f"sensor_{sensor}"], color=PALETTE[index], lw=1.65)
        axis.axvline(cycle, linestyle=":", color=PALETTE[2], alpha=0.9)
        axis.set_ylabel(f"Sensor {sensor}\n(raw)")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.grid(axis="y")
        if index < len(drivers) - 1:
            axis.tick_params(labelbottom=False)
    if drivers:
        axes[-1, 0].set_xlabel(f"Engine cycle · last {len(recent)} observations")
    return save_figure(fig, data.figures_dir(), "decision_explanation_card")


def _counterfactual(data: DataConfig, families: dict) -> Path | None:
    observed = [
        (name.split()[1], result["counterfactual"])
        for name, result in families.items()
        if name.startswith("FD001 ") and result.get("counterfactual", {}).get("evaluated")
    ]
    if not observed:
        return None
    x = np.arange(len(observed))
    fig, axis = plt.subplots(figsize=(6.4, 4.15), layout="constrained")
    for offset, key, color, label in (
        (-0.18, "targeted_rate", PALETTE[0], "SHAP-selected sensors"),
        (0.18, "random_rate", PALETTE[1], "Random sensors"),
    ):
        bars = axis.bar(
            x + offset, [row[key] for _, row in observed], 0.33, color=color, label=label
        )
        axis.bar_label(bars, labels=[f"{row[key]:.2%}" for _, row in observed], padding=3)
    axis.set(
        title="Decision delay after healthy-mean replacement",
        ylabel="Interventions crossing the RUL threshold",
        ylim=(0, 1.11),
        xticks=x,
        xticklabels=[f"{name.upper()}\n{row['evaluated']} decisions" for name, row in observed],
    )
    axis.set_yticks(np.arange(6) / 5)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2)
    return save_figure(fig, data.figures_dir(), "decision_explanation_counterfactual")


def _agreement(data: DataConfig, overlap: dict | None) -> Path | None:
    if overlap is None or not overlap["values"]:
        return None
    counts = Counter(overlap["values"])
    scores = sorted(counts)
    fig, axis = plt.subplots(figsize=(6.4, 3.7), layout="constrained")
    bars = axis.bar(range(len(scores)), [counts[x] for x in scores], color=PALETTE[1], width=0.7)
    axis.bar_label(bars, padding=3)
    axis.set(
        title="GRU–XGBoost agreement on RUL drivers",
        xlabel="Jaccard overlap at each model's decision cycle",
        ylabel="Engines",
        xticks=range(len(scores)),
        xticklabels=[f"{x:.2f}" for x in scores],
        ylim=(0, max(counts.values()) * 1.18),
    )
    axis.grid(axis="y")
    return save_figure(fig, data.figures_dir(), "decision_explanation_agreement")


def generate_decision_figures(data: DataConfig) -> list[Path]:
    """Render plots from completed stages of the saved study."""
    summary = json.loads((data.metrics_dir() / f"{SUMMARY}.json").read_text(encoding="utf-8"))
    case = summary["cases"]["near_median_decision"]
    with plt.rc_context(THEME):
        paths = [
            _card(data, case) if case is not None else None,
            _counterfactual(data, summary["families"]),
            _agreement(data, summary["gru_xgboost_overlap"]),
        ]
    return [path for path in paths if path is not None]
