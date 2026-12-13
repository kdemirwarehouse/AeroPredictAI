"""Figures for ADR 018: GRU sensitivity and warning heat maps, and a frozen-sensor example."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from aeropredict.config import DataConfig
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure
from aeropredict.robustness.faults import FAULT_LABELS

HARM = LinearSegmentedColormap.from_list("harm", ["#FBEFE9", "#C95834", "#5E2411"])
NOTICE = LinearSegmentedColormap.from_list("notice", ["#E8F5F6", "#087E8B", "#06353B"])


def _matrix(rows: pd.DataFrame, model: str, column: str) -> tuple[np.ndarray, list[str], int]:
    part = rows[rows["model"] == model]
    labels = list(dict.fromkeys(part["sensors"]))
    singles = sum(1 for s in labels if "+" not in s)
    faults = [f for f in FAULT_LABELS if f in set(part["fault"])]
    pivot = part.pivot(index="sensors", columns="fault", values=column).loc[labels, faults]
    return pivot.to_numpy(), labels, singles


def heatmap(
    rows: pd.DataFrame,
    model: str,
    column: str,
    title: str,
    colorbar: str,
    cmap: LinearSegmentedColormap,
    as_percent: bool,
    directory: Path,
    name: str,
) -> Path:
    """Sensor (and sensor pair) × fault type heat map with the value written in every cell."""
    values, labels, singles = _matrix(rows, model, column)
    faults = [FAULT_LABELS[f] for f in FAULT_LABELS if f in set(rows["fault"])]
    low = 0.0
    high = 1.0 if as_percent else float(max(values.max(), 1.0))
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(6.6, 0.36 * len(labels) + 2.0), layout="constrained")
        image = axis.imshow(values, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                shade = (value - low) / (high - low)
                text = f"{100 * value:.0f}" if as_percent else f"{value:.1f}"
                axis.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if shade > 0.55 else "#14283C",
                )
        axis.set_xticks(range(len(faults)), faults)
        axis.set_yticks(range(len(labels)), [s.replace("sensor_", "s") for s in labels])
        axis.xaxis.tick_top()
        axis.tick_params(length=0)
        axis.axhline(singles - 0.5, color="white", lw=4)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(title, loc="left", pad=28)
        figure.colorbar(image, ax=axis, shrink=0.6, label=colorbar)
    return save_figure(figure, directory, name)


def example_figure(example: pd.DataFrame, directory: Path) -> Path:
    """Clean and frozen-sensor GRU estimates along one engine, with warnings marked."""
    unit, sensor = int(example["unit_id"].iloc[0]), example["sensor"].iloc[0]
    onset = int(example["onset_cycle"].iloc[0])
    cycles = example["cycle"].to_numpy()
    with plt.rc_context(THEME):
        figure, (top, rug) = plt.subplots(
            2,
            1,
            figsize=(8.2, 5.2),
            sharex=True,
            height_ratios=(4, 1.3),
            layout="constrained",
        )
        top.plot(cycles, example["rul"], color="#6B7A8C", lw=1.4, ls="--", label="True RUL")
        top.plot(cycles, example["pred_clean"], color=PALETTE[0], lw=1.8, label="GRU, clean input")
        top.plot(
            cycles,
            example["pred_fault"],
            color=PALETTE[2],
            lw=1.8,
            label=f"GRU, {sensor} frozen from cycle {onset}",
        )
        top.axvline(onset, color="#6B7A8C", lw=1, ls=":")
        top.set(ylabel="RUL (cycles)", title=f"Engine {unit}: effect of a frozen {sensor}")
        top.grid(axis="y")
        top.legend(frameon=False, loc="upper right")
        monitors = (
            ("warn_isolation_forest_fault", "Isolation Forest"),
            ("warn_autoencoder_fault", "Autoencoder"),
            ("warn_rules_fault", "Rule checks"),
        )
        for position, (column, _) in enumerate(monitors):
            fired = example[column].to_numpy(dtype=bool)
            rug.plot(
                cycles[fired], np.full(fired.sum(), position), "|", color=PALETTE[2], markersize=9
            )
        rug.set_yticks(range(len(monitors)), [label for _, label in monitors])
        rug.set_ylim(-0.7, len(monitors) - 0.3)
        rug.axvline(onset, color="#6B7A8C", lw=1, ls=":")
        rug.set(xlabel="Cycle (warnings on the faulty input)")
    return save_figure(figure, directory, "sensor_fault_example")


def generate_fault_figures(data: DataConfig) -> list[Path]:
    """Draw the three ADR 018 figures from the saved CSV outputs."""
    metrics = data.metrics_dir()
    rows = pd.read_csv(metrics / "sensor_faults.csv")
    summary = json.loads((metrics / "sensor_faults_summary.json").read_text(encoding="utf-8"))
    model = "gru" if "gru" in summary["models"] else summary["models"][0]
    directory = data.figures_dir()
    paths = [
        heatmap(
            rows,
            model,
            "rmse_increase",
            f"{model.upper()}: RMSE increase under a sensor fault (cycles)",
            "RMSE increase (cycles)",
            HARM,
            False,
            directory,
            "sensor_fault_heatmap_rmse",
        ),
        heatmap(
            rows,
            model,
            "warn_any",
            "Warning rate of the Isolation Forest or autoencoder (%)",
            "Share of faulty windows with a warning",
            NOTICE,
            True,
            directory,
            "sensor_fault_heatmap_warning",
        ),
    ]
    example = metrics / "sensor_faults_example.csv"
    if example.is_file():
        paths.append(example_figure(pd.read_csv(example), directory))
    return paths
