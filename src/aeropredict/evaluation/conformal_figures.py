"""Figures for the conformal intervals: GRU official test engines and CV coverage by band."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.conformal import METHODS
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure

BAND_ORDER = ("0-30", "30-80", "80-150", "150+")
METHOD_LABELS = {
    "m1_symmetric": "M1 symmetric",
    "m2_asymmetric": "M2 asymmetric",
    "m3_mondrian": "M3 Mondrian",
}


V2_LABELS = {
    "m3b_equal_mass": "M3b equal-mass Mondrian",
    "m4_normalized": "M4 normalized",
    "m4a_normalized_asymmetric": "M4a normalized asymmetric",
}


def test_intervals_figure(intervals: pd.DataFrame, method: str, directory: Path) -> Path:
    """Official test engines ordered by true RUL with the point estimate and the 90% interval."""
    table = intervals.sort_values("rul").reset_index(drop=True)
    inside = (table["rul"] >= table["lower_90"]) & (table["rul"] <= table["upper_90"])
    positions = np.arange(len(table))
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
        for flag, color, label in (
            (True, PALETTE[0], "Inside the 90% interval"),
            (False, PALETTE[2], "Outside the 90% interval"),
        ):
            part = table[inside == flag]
            axis.vlines(
                part.index, part["lower_90"], part["upper_90"], color=color, lw=2, alpha=0.5
            )
            axis.scatter(part.index, part["rul"], color=color, s=16, zorder=3, label=label)
        axis.scatter(
            positions,
            table["predicted_rul"],
            marker="_",
            s=40,
            color="#14283C",
            label="GRU estimate",
        )
        axis.set(
            title=f"GRU official test · {method} 90% interval "
            f"(coverage {inside.mean():.0%}, {int((~inside).sum())} outside)",
            xlabel="Engines ordered by true RUL",
            ylabel="RUL (cycles)",
        )
        axis.grid(axis="y")
        axis.legend(loc="upper left", fontsize=8)
        return save_figure(figure, directory, "conformal_test_intervals")


def coverage_by_band_figure(cv: dict, directory: Path, model: str = "gru") -> Path:
    """CV coverage of each method per true-RUL band, at 80% and 90%, with the target line."""
    table = pd.DataFrame(cv["results"][model])
    with plt.rc_context(THEME):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
        width = 0.26
        for axis, level in zip(axes, (0.8, 0.9), strict=True):
            for index, method in enumerate(METHODS):
                part = table[(table["method"] == method) & (table["level"] == level)].set_index(
                    "band"
                )
                values = [part.loc[band, "coverage"] for band in BAND_ORDER]
                axis.bar(
                    np.arange(len(BAND_ORDER)) + (index - 1) * width,
                    values,
                    width,
                    color=PALETTE[index],
                    label=METHOD_LABELS[method],
                )
            axis.axhline(level, color="#14283C", ls="--", lw=1.2, label=f"Target {level:.0%}")
            axis.set_xticks(np.arange(len(BAND_ORDER)), [f"RUL {b}" for b in BAND_ORDER])
            axis.set(title=f"{level:.0%} intervals", ylim=(0, 1.05))
            axis.grid(axis="y")
        axes[0].set_ylabel("Coverage (mean over 15 folds)")
        axes[1].legend(loc="upper right", fontsize=8)
        figure.suptitle(f"{model.upper()} · cross-conformal coverage by true RUL band")
        return save_figure(figure, directory, "conformal_coverage_by_band")


V2_BANDS = ("0-30", "30-80", "80-150")


def method_comparison_figure(
    cv_v2: dict, selected: str, directory: Path, model: str = "gru"
) -> Path:
    """M1 against the ADR 016 method: width and coverage by true-RUL band at 90% (CV, 15 folds)."""
    table = pd.DataFrame(cv_v2["results"][model])
    methods = ("m1_symmetric", selected)
    labels = {**METHOD_LABELS, **V2_LABELS}
    with plt.rc_context(THEME):
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
        positions = np.arange(len(V2_BANDS))
        for index, method in enumerate(methods):
            part = table[(table["method"] == method) & (table["level"] == 0.9)].set_index("band")
            for axis, field in zip(axes, ("width", "coverage"), strict=True):
                values = [part.loc[band, field] for band in V2_BANDS]
                bars = axis.bar(
                    positions + (index - 0.5) * 0.36,
                    values,
                    0.36,
                    color=PALETTE[index],
                    label=labels[method],
                )
                axis.bar_label(
                    bars, fmt="%.0f" if field == "width" else "%.2f", fontsize=8, padding=2
                )
        axes[0].set(title="Mean width", ylabel="Cycles")
        axes[1].axhline(0.9, color="#14283C", ls="--", lw=1.2, label="Target 90%")
        axes[1].set(title="Coverage", ylabel="Coverage (mean over 15 folds)", ylim=(0, 1.12))
        for axis in axes:
            axis.set_xticks(positions, [f"RUL {b}" for b in V2_BANDS])
            axis.grid(axis="y")
        axes[1].legend(loc="lower right", fontsize=8)
        figure.suptitle(
            f"{model.upper()} · 90% intervals by true RUL band: M1 against {labels[selected]}"
        )
        return save_figure(figure, directory, "conformal_v2_by_band")


def generate_conformal_figures(data: DataConfig) -> list[Path]:
    """Render both figures from the saved CV and official test outputs."""
    output = data.metrics_dir()
    cv = json.loads((output / "conformal_cv.json").read_text(encoding="utf-8"))
    figures = [coverage_by_band_figure(cv, data.figures_dir())]
    result = output / "day3_conformal_test.json"
    if result.exists():
        method = json.loads(result.read_text(encoding="utf-8"))["method"]
        intervals = pd.read_csv(output / "day3_conformal_test_intervals.csv")
        figures.append(test_intervals_figure(intervals, method, data.figures_dir()))
    cv_v2 = output / "conformal_v2_cv.json"
    selection_v2 = output / "conformal_v2_selection.json"
    if cv_v2.exists() and selection_v2.exists():
        selected = json.loads(selection_v2.read_text(encoding="utf-8"))["selected"]
        figures.append(
            method_comparison_figure(
                json.loads(cv_v2.read_text(encoding="utf-8")), selected, data.figures_dir()
            )
        )
    return figures
