"""Figures for ADR 019: engine caps, example engines, and fixed versus onset RMSE."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.anomaly.onset import CAP_RANGE, FALLBACK_CAP
from aeropredict.config import DataConfig
from aeropredict.evaluation.onset_report import CAPS_FILE, EXAMPLES_FILE, REPORT_JSON
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure

FIXED_COLOR, ONSET_COLOR, MUTED = PALETTE[1], PALETTE[2], "#6B7A8C"


def cap_histogram(caps: pd.DataFrame, directory: Path) -> Path:
    """Histogram of every (fold, engine) cap with the old fixed cap of 125 marked."""
    low, high = CAP_RANGE
    edges = np.arange(low, high + 10, 10)
    counts, _ = np.histogram(caps["cap"], bins=edges)
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
        axis.bar(edges[:-1] + 5, counts, width=8, color=ONSET_COLOR)
        axis.axvline(FALLBACK_CAP, color=FIXED_COLOR, lw=2, ls="--")
        axis.text(
            FALLBACK_CAP + 2, counts.max() * 0.62, "fixed cap 125", color=FIXED_COLOR, fontsize=10
        )
        for edge in (low, high):
            axis.axvline(edge, color=MUTED, lw=1, ls=":")
        clipped = int((caps["onset_rul"] < low).sum())
        axis.text(
            low + 11,
            counts.max() * 0.9,
            f"{clipped} of {len(caps)} caps ({clipped / len(caps):.1%})\nclipped up to {low}",
            color="#14283C",
            fontsize=9,
            va="top",
        )
        axis.set(
            xlabel="Engine cap (cycles; dotted lines mark the [80, 200] clip)",
            ylabel="(Fold, engine) caps",
            title="Caps from degradation onset: almost every engine hits the lower clip",
        )
        axis.grid(axis="y")
    return save_figure(figure, directory, "onset_cap_histogram")


def pick_examples(table: pd.DataFrame, count: int = 3) -> list[int]:
    """Engines with the smallest, median, and largest cap (ties broken by lifetime)."""
    engines = table.drop_duplicates("unit_id").sort_values(["cap", "lifetime", "unit_id"])
    positions = np.linspace(0, len(engines) - 1, count).round().astype(int)
    return [int(engines["unit_id"].iloc[p]) for p in positions]


def example_figure(table: pd.DataFrame, directory: Path) -> Path:
    """Health score with onset marker (top) and fixed versus onset labels (bottom)."""
    units = pick_examples(table)
    with plt.rc_context(THEME):
        figure, axes = plt.subplots(
            2, len(units), figsize=(11.5, 6.2), sharex="col", layout="constrained"
        )
        for column, unit in enumerate(units):
            rows = table[table["unit_id"] == unit].sort_values("cycle")
            lifetime = int(rows["lifetime"].iloc[0])
            cap = float(rows["cap"].iloc[0])
            onset = rows["onset_cycle"].iloc[0]
            rul = lifetime - rows["cycle"]
            top, bottom = axes[0, column], axes[1, column]
            top.plot(rows["cycle"], rows["raw_score"], color=PALETTE[0], lw=1.4)
            top.axhline(rows["threshold"].iloc[0], color=MUTED, lw=1, ls="--")
            if pd.notna(onset):
                top.axvline(onset, color=ONSET_COLOR, lw=1.8)
                top.annotate(
                    f"onset, cycle {int(onset)}",
                    (onset, rows["raw_score"].max()),
                    xytext=(6, -4) if onset < 0.2 * lifetime else (-6, -4),
                    textcoords="offset points",
                    ha="left" if onset < 0.2 * lifetime else "right",
                    va="top",
                    color=ONSET_COLOR,
                    fontsize=9,
                )
            top.set_title(f"Engine {unit}: life {lifetime}, cap {cap:.0f}")
            bottom.plot(rows["cycle"], rul, color="#B8C4D2", lw=1.2, label="true RUL")
            bottom.plot(
                rows["cycle"],
                np.minimum(rul, FALLBACK_CAP),
                color=FIXED_COLOR,
                lw=2,
                label="fixed label (125)",
            )
            bottom.plot(
                rows["cycle"],
                np.minimum(rul, cap),
                color=ONSET_COLOR,
                lw=2,
                ls="--",
                label="onset label",
            )
            bottom.set(xlabel="Cycle")
            top.grid(axis="y")
            bottom.grid(axis="y")
        axes[0, 0].set(ylabel="Isolation Forest score\n(dashed: alarm threshold)")
        axes[1, 0].set(ylabel="Training label (cycles)")
        axes[1, 0].legend(loc="upper right", frameon=False, fontsize=9)
        figure.suptitle("Fold 0, repeat 0: smallest, median, and largest cap", fontsize=11)
    return save_figure(figure, directory, "onset_example_engines")


def rmse_figure(report: dict, directory: Path) -> Path:
    """Main RMSE per family for the fixed cap and the onset caps, with 95% bootstrap intervals."""
    families = list(report["families"])
    positions = np.arange(len(families))
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
        for shift, label, color, ci_key, value_key in (
            (-0.19, "fixed cap 125", FIXED_COLOR, "fixed_ci", "rmse_fixed"),
            (0.19, "onset caps", ONSET_COLOR, "onset_ci", "rmse_onset"),
        ):
            values = np.array([report["families"][f]["main"][value_key] for f in families])
            cis = np.array([report["families"][f]["main"][ci_key] for f in families])
            axis.bar(positions + shift, values, width=0.34, color=color, label=label)
            axis.errorbar(
                positions + shift,
                values,
                yerr=[values - cis[:, 0], cis[:, 1] - values],
                fmt="none",
                ecolor="#14283C",
                elinewidth=1.2,
                capsize=3,
            )
            for x, v, high in zip(positions + shift, values, cis[:, 1], strict=True):
                axis.text(x, high + 0.7, f"{v:.1f}", ha="center", fontsize=9)
        axis.set_xticks(positions, families)
        axis.set(
            ylabel="RMSE at true RUL <= 150 (cycles)",
            title="Fixed cap 125 against engine caps from onset (95% bootstrap interval)",
        )
        axis.set_ylim(0, 40)
        axis.legend(frameon=False, loc="upper left")
        axis.grid(axis="y")
    return save_figure(figure, directory, "onset_rmse_by_family")


def generate_onset_figures(data: DataConfig) -> list[Path]:
    """Draw the three ADR 019 figures from the saved pre-analysis and report files."""
    source, directory = data.metrics_dir(), data.figures_dir()
    caps = pd.read_csv(source / CAPS_FILE)
    examples = pd.read_csv(source / EXAMPLES_FILE)
    report = json.loads((source / REPORT_JSON).read_text(encoding="utf-8"))
    return [
        cap_histogram(caps, directory),
        example_figure(examples, directory),
        rmse_figure(report, directory),
    ]
