"""Figures for the benchmark card: main-metric uncertainty and error by RUL band."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.benchmark import band_labels
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure

SHORT = {
    "linear_regression": "LinReg",
    "random_forest": "RF",
    "xgboost": "XGB",
    "dummy": "Dummy",
    "mlp": "MLP",
}
TARGET = {"linear": "lin", "piecewise": "pw"}


def _label(row: pd.Series) -> str:
    return f"{SHORT[row['model']]} · {row['feature_mode']} · {TARGET[row['target']]}"


def rmse_interval_figure(ranking: pd.DataFrame, limit: int, caption: str, directory: Path) -> Path:
    """Plot each candidate's mean main RMSE with its 95% engine-bootstrap interval."""
    table = ranking.iloc[::-1]
    labels = table.apply(_label, axis=1)
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
        lower = (table["rmse_mean"] - table["rmse_ci_low"]).clip(lower=0)
        upper = (table["rmse_ci_high"] - table["rmse_mean"]).clip(lower=0)
        colors = [PALETTE[0] if t == "piecewise" else PALETTE[2] for t in table["target"]]
        axis.errorbar(
            table["rmse_mean"], labels, xerr=[lower, upper], fmt="none", ecolor="#26374A", lw=1.2
        )
        axis.scatter(table["rmse_mean"], labels, c=colors, s=40, zorder=3)
        axis.grid(axis="x")
        axis.set(
            title=f"{caption} · RMSE for true RUL ≤ {limit}",
            xlabel="RMSE (cycles), mean over folds with 95% bootstrap interval",
        )
        axis.scatter([], [], c=PALETTE[0], label="piecewise target")
        axis.scatter([], [], c=PALETTE[2], label="linear target")
        axis.legend(loc="center right")
        return save_figure(figure, directory, "benchmark_rmse_ci")


def rmse_by_band_figure(
    ranking: pd.DataFrame, bands: pd.DataFrame, limit: int, caption: str, directory: Path
) -> Path:
    """Draw grouped bars of RMSE per RUL band for the five best candidates plus Dummy."""
    labels = band_labels(limit)
    keys = ["model", "feature_mode", "target"]
    chosen = ranking.head(5)
    dummy = ranking.loc[ranking["model"].eq("dummy")].head(1)
    chosen = pd.concat([chosen, dummy]).drop_duplicates(keys)
    width = 0.8 / len(chosen)
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
        colors = (*PALETTE, "#8A99A8", "#B9C4CF")
        for i, (_, row) in enumerate(chosen.iterrows()):
            subset = bands.merge(row[keys].to_frame().T, on=keys).set_index("rul_band")
            values = [subset["rmse"].get(label, np.nan) for label in labels]
            axis.bar(
                np.arange(len(labels)) + (i - (len(chosen) - 1) / 2) * width,
                values,
                width * 0.92,
                color=colors[i % len(colors)],
                label=_label(row),
            )
        axis.set_ylim(0, axis.get_ylim()[1] * 1.1)
        axis.axvspan(len(labels) - 1.5, len(labels) - 0.5, color="#E8D9D2", alpha=0.7, zorder=0)
        axis.text(
            len(labels) - 1,
            axis.get_ylim()[1] * 0.97,
            "outside selection range",
            ha="center",
            va="top",
            fontsize=9,
        )
        axis.set_xticks(range(len(labels)), labels)
        axis.set(
            title=f"{caption} · RMSE by true RUL band",
            xlabel="True RUL band (cycles)",
            ylabel="RMSE (cycles)",
        )
        axis.legend(fontsize=8, ncols=2, loc="upper left")
        return save_figure(figure, directory, "benchmark_rmse_by_band")


def generate_benchmark_figures(data: DataConfig) -> list[Path]:
    """Render both benchmark figures from ``benchmark_card.json``."""
    card = json.loads((data.metrics_dir() / "benchmark_card.json").read_text(encoding="utf-8"))
    ranking, bands = pd.DataFrame(card["ranking"]), pd.DataFrame(card["bands"])
    limit = card["protocol"]["selection_max_rul"]
    return [
        rmse_interval_figure(ranking, limit, data.subset, data.figures_dir()),
        rmse_by_band_figure(ranking, bands, limit, data.subset, data.figures_dir()),
    ]
