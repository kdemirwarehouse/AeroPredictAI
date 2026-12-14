"""Render ADR 021 tables without loading any model or SHAP dependency."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, load_data_config
from aeropredict.evaluation.plotting import save_figure

MODELS = {"xgboost": ("XGBoost", "#266d9b"), "gru": ("GRU", "#b8482d")}


def _sensors(names):
    return sorted(names, key=lambda name: int(name.split("_")[-1]))


def _labels(sensors):
    return [sensor.split("_")[-1] for sensor in sensors]


def _global(table: pd.DataFrame, output: Path) -> Path:
    pivot = table.pivot(index="sensor", columns="model", values="mean_abs_shap")
    sensors = _sensors(pivot.index)
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    x = np.arange(len(sensors))
    width = 0.34
    for index, (model, (label, color)) in enumerate(MODELS.items()):
        if model in pivot:
            ax.bar(
                x + (index - 0.5) * width,
                pivot.loc[sensors, model],
                width,
                label=label,
                color=color,
            )
    ax.set(title="FD001 sensor importance", xlabel="Sensor", ylabel="Mean absolute SHAP (cycles)")
    ax.set_xticks(x, _labels(sensors))
    ax.legend(frameon=False)
    return save_figure(fig, output, "shap_global")


def _bands(table: pd.DataFrame, output: Path) -> Path:
    pivot = table[table["model"] == "gru"].pivot(
        index="sensor", columns="band", values="mean_abs_shap"
    )
    sensors = _sensors(pivot.index)
    piv = pivot.loc[sensors].reindex(columns=["0–30", "30–80", "80–150"])
    fig, ax = plt.subplots(figsize=(6, 7), layout="constrained")
    heatmap = ax.imshow(piv, cmap="viridis", aspect="auto", vmin=0)
    ax.set(
        title="GRU sensor importance by remaining life", xlabel="True RUL (cycles)", ylabel="Sensor"
    )
    ax.set_xticks(np.arange(len(piv.columns)), piv.columns)
    ax.set_yticks(np.arange(len(sensors)), _labels(sensors))
    fig.colorbar(heatmap, ax=ax, label="Mean absolute SHAP (cycles)")
    return save_figure(fig, output, "shap_rul_bands")


def _time(table: pd.DataFrame, output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(table["step"], table["mean_abs_shap"], color=MODELS["gru"][1], linewidth=2)
    ax.axvspan(
        table["step"].max() - 4.5,
        table["step"].max() + 0.5,
        color="#f3ded7",
        label="Last five cycles",
    )
    ax.set(
        title="GRU attribution across the input window",
        xlabel="Window step (oldest to newest)",
        ylabel="Mean absolute cell SHAP (cycles)",
        ylim=(0, None),
    )
    ax.set_xticks([1, *table.loc[table["step"].mod(5).eq(0), "step"]])
    ax.legend(frameon=False)
    return save_figure(fig, output, "shap_time")


def _deletion(table: pd.DataFrame, output: Path) -> Path:
    groups = list(table.groupby("model", sort=False))
    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(4.8 * len(groups), 4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (model, rows) in zip(axes[0], groups, strict=True):
        label, color = MODELS[model]
        ax.plot(rows["k"], rows["shap_change"], marker="o", color=color, label="Top SHAP sensors")
        ax.plot(
            rows["k"],
            rows["random_change"],
            marker="s",
            linestyle="--",
            color="#535c65",
            label="Random sensors",
        )
        ax.set(title=label, xlabel="Sensors replaced", xticks=rows["k"], ylim=(0, None))
        ax.legend(frameon=False)
    axes[0, 0].set_ylabel("Mean absolute prediction change (cycles)")
    fig.suptitle("FD001 mean-replacement deletion test")
    return save_figure(fig, output, "shap_deletion")


def _transfer(table: pd.DataFrame, output: Path) -> Path:
    gru = table[table["model"] == "gru"]
    pivot = gru.pivot(index="sensor", columns="cluster", values="mean_abs_shap")
    gap = gru.drop_duplicates("sensor").set_index("sensor")["near_failure_b_minus_a"]
    sensors = _sensors(pivot.index)
    y = np.arange(len(sensors))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    for label, offset, color in (("A", -0.19, "#287f71"), ("B", 0.19, "#a94a66")):
        left.barh(
            y + offset,
            pivot.loc[sensors, label],
            height=0.36,
            color=color,
            label=f"Cluster {label}",
        )
    left.set(title="Global importance", xlabel="Mean absolute SHAP (cycles)", ylabel="Sensor")
    left.set_yticks(y, _labels(sensors))
    left.invert_yaxis()
    left.legend(frameon=False)
    delta = gap.loc[sensors].to_numpy()
    right.barh(y, delta, color=np.where(delta >= 0, "#a94a66", "#287f71"))
    right.axvline(0, color="#535c65", linewidth=0.8)
    right.set(
        title="Near failure (true RUL < 30)", xlabel="Mean signed SHAP difference, B − A (cycles)"
    )
    fig.suptitle("FD003 GRU attributions by inferred cluster")
    return save_figure(fig, output, "shap_transfer")


def generate_shap_figures(data: DataConfig) -> list[Path]:
    """Draw the five figures for available ADR 021 results."""
    metrics, output = data.metrics_dir(), data.figures_dir()
    result = json.loads((metrics / "shap_summary.json").read_text(encoding="utf-8"))
    paths = [_global(pd.read_csv(metrics / "shap_global.csv"), output)]
    if "gru" in result["points"]:
        paths += [
            _bands(pd.read_csv(metrics / "shap_bands.csv"), output),
            _time(pd.read_csv(metrics / "shap_time.csv"), output),
        ]
    paths.append(_deletion(pd.read_csv(metrics / "shap_deletion.csv"), output))
    if "gru" in result.get("transfer", {}):
        transfer = load_data_config("FD003").metrics_dir() / "shap_transfer.csv"
        paths.append(_transfer(pd.read_csv(transfer), output))
    return paths
