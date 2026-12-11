"""Figures comparing CV estimates with the Day 2 official test, and the selected model's fit."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure


def cv_vs_test_figure(
    metrics: pd.DataFrame, selection: dict, caption: str, directory: Path
) -> Path:
    """Show each family's CV RMSE with its 95% interval beside its official test RMSE."""
    table = metrics.sort_values("cv_rmse", ascending=False).reset_index(drop=True)
    intervals = np.array([selection["family_best"][f]["cv_rmse_ci"] for f in table["family"]])
    positions = np.arange(len(table))
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(8, 5.5), layout="constrained")
        axis.errorbar(
            table["cv_rmse"],
            positions + 0.12,
            xerr=[table["cv_rmse"] - intervals[:, 0], intervals[:, 1] - table["cv_rmse"]],
            fmt="o",
            color=PALETTE[1],
            ecolor=PALETTE[1],
            capsize=3,
            label="CV RMSE (RUL ≤ 150), mean and 95% interval",
        )
        axis.scatter(
            table["rmse"],
            positions - 0.12,
            marker="D",
            color=PALETTE[2],
            label="Official test RMSE",
        )
        if "rmse_seed_min" in table:
            seeds = table.dropna(subset=["rmse_seed_min"])
            axis.hlines(
                seeds.index - 0.12,
                seeds["rmse_seed_min"],
                seeds["rmse_seed_max"],
                color=PALETTE[2],
                lw=3,
                alpha=0.4,
                label="Test RMSE range over 3 seeds",
            )
        axis.set_yticks(positions, table["family"])
        axis.grid(axis="x")
        axis.set(title=f"{caption} · CV estimate vs official test", xlabel="RMSE (cycles)")
        axis.legend(loc="lower right", fontsize=8)
        return save_figure(figure, directory, "cv_vs_official_test")


def actual_vs_predicted_figure(predictions: pd.DataFrame, title: str, directory: Path) -> Path:
    """Scatter true against predicted RUL for the selected model's test engines."""
    rmse = float(np.sqrt(np.mean(predictions["error"] ** 2)))
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(6, 6), layout="constrained")
        axis.scatter(predictions["rul"], predictions["predicted_rul"], s=26, color=PALETTE[0])
        top = max(predictions["rul"].max(), predictions["predicted_rul"].max()) * 1.05
        axis.plot([0, top], [0, top], color="#26374A", lw=1, label="Perfect prediction")
        axis.set(
            title=f"{title} · RMSE {rmse:.1f}",
            xlabel="True RUL at last observation (cycles)",
            ylabel="Predicted RUL (cycles)",
            xlim=(0, top),
            ylim=(0, top),
        )
        axis.legend(loc="upper left")
        return save_figure(figure, directory, "selected_actual_vs_predicted")


def generate_final_figures(data: DataConfig) -> list[Path]:
    """Render both figures from ``day2_*`` outputs and ``selection.json``."""
    output = data.metrics_dir()
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(output / "day2_official_test_metrics.csv")
    predictions = pd.read_csv(output / "day2_official_test_predictions.csv")
    family = json.loads((output / "day2_final.json").read_text(encoding="utf-8"))["selected_family"]
    chosen = predictions.loc[predictions["family"].eq(family)]
    return [
        cv_vs_test_figure(metrics, selection, data.subset, data.figures_dir()),
        actual_vs_predicted_figure(
            chosen, f"{data.subset} · {family} (seed mean)", data.figures_dir()
        ),
    ]
