"""Figures for ADR 017: health score trajectories, warning rates, and GRU error versus score."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure

DETECTOR_COLORS = {"isolation_forest": PALETTE[0], "autoencoder": PALETTE[2]}
DETECTOR_LABELS = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder"}
SCENARIOS = (
    ("S1 FD001 validation", "S1\nFD001 val"),
    ("S2-A FD003 cluster A", "S2-A\nFD003 A"),
    ("S2-B FD003 cluster B", "S2-B\nFD003 B"),
    ("S3 FD002 raw", "S3\nFD002 raw"),
)


def pick_engines(table: pd.DataFrame, count: int = 3) -> list[int]:
    """Deterministic example engines of fold 0: the shortest, median, and longest lifetime."""
    lifetime = table[table["fold"] == 0].groupby("unit_id")["cycle"].max().sort_values()
    positions = np.linspace(0, len(lifetime) - 1, count).round().astype(int)
    return [int(lifetime.index[p]) for p in positions]


def health_figure(table: pd.DataFrame, directory: Path) -> Path:
    """Health score of both detectors for three validation engines against the true RUL."""
    engines = pick_engines(table)
    with plt.rc_context(THEME):
        figure, axes = plt.subplots(
            1, len(engines), figsize=(11, 3.6), sharey=True, layout="constrained"
        )
        for axis, unit in zip(axes, engines, strict=True):
            for name, color in DETECTOR_COLORS.items():
                rows = table[(table["detector"] == name) & (table["unit_id"] == unit)]
                rows = rows.sort_values("cycle")
                axis.plot(
                    rows["rul"], rows["health"], color=color, lw=1.6, label=DETECTOR_LABELS[name]
                )
                first = rows[rows["alarm"]]
                if len(first):
                    axis.plot(
                        first["rul"].iloc[0],
                        first["health"].iloc[0],
                        "o",
                        color=color,
                        markersize=8,
                        markeredgecolor="white",
                        markeredgewidth=1.5,
                    )
            axis.axhline(0.99, color="#6B7A8C", lw=1, ls="--", label="Alarm threshold (99th pct)")
            axis.invert_xaxis()
            axis.grid(axis="y")
            axis.set(title=f"Engine {unit}", xlabel="True RUL (cycles, failure on the right)")
        axes[0].set(ylabel="Health score (0 healthy, 1 very abnormal)", ylim=(-0.02, 1.04))
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False
        )
        figure.suptitle("Health score on three FD001 validation engines (dot = first alarm)")
        return save_figure(figure, directory, "anomaly_health")


def warning_rate_figure(ood: dict, directory: Path) -> Path:
    """Warning rate per scenario, the two detectors side by side, with 95% intervals."""
    detectors = list(ood["detectors"])
    positions = np.arange(len(SCENARIOS))
    width = 0.36
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
        for shift, name in zip(
            np.linspace(-width / 2, width / 2, len(detectors)), detectors, strict=True
        ):
            cells = [ood["scenarios"][key][name]["all"] for key, _ in SCENARIOS]
            rates = np.array([c["rate"] for c in cells])
            low = rates - np.array([c["ci"][0] for c in cells])
            high = np.array([c["ci"][1] for c in cells]) - rates
            bars = axis.bar(
                positions + shift,
                rates * 100,
                width * 0.92,
                color=DETECTOR_COLORS[name],
                label=DETECTOR_LABELS[name],
            )
            axis.errorbar(
                positions + shift,
                rates * 100,
                yerr=[low * 100, high * 100],
                fmt="none",
                ecolor="#26374A",
                capsize=3,
                lw=1,
            )
            for bar, rate in zip(bars, rates, strict=True):
                axis.annotate(
                    f"{rate * 100:.0f}%",
                    (bar.get_x() + bar.get_width() / 2, rate * 100 + 3),
                    ha="center",
                    fontsize=8,
                )
        axis.set_xticks(positions, [label for _, label in SCENARIOS])
        axis.set(
            ylabel="Warning rate at protocol cutoffs (%)",
            ylim=(0, 112),
            title="Out-of-distribution warning rate by scenario (95% engine bootstrap)",
        )
        axis.grid(axis="y")
        axis.legend(loc="upper left", fontsize=8, frameon=False)
        return save_figure(figure, directory, "anomaly_warning_rates")


def error_scatter_figure(points: pd.DataFrame, ood: dict, directory: Path) -> Path:
    """FD003 GRU error (prediction − truth) against the anomaly score, with the warning line."""
    detectors = [d for d in DETECTOR_COLORS if d in set(points["detector"])]
    with plt.rc_context(THEME):
        figure, axes = plt.subplots(
            1,
            len(detectors),
            figsize=(5.6 * len(detectors), 4.4),
            sharey=True,
            layout="constrained",
        )
        for axis, name in zip(np.atleast_1d(axes), detectors, strict=True):
            rows = points[points["detector"] == name]
            threshold = ood["detectors"][name]["full_fit"]["threshold"]
            for cluster, marker, color in (
                ("A", "o", "#6B7A8C"),
                ("B", "^", DETECTOR_COLORS[name]),
            ):
                part = rows[rows["cluster"] == cluster]
                axis.scatter(
                    part["raw_score"],
                    part["error"],
                    s=14,
                    marker=marker,
                    color=color,
                    alpha=0.6,
                    edgecolors="none",
                    label=f"Cluster {cluster} (n={len(part)})",
                )
            axis.axvline(threshold, color="#14283C", lw=1.2, ls="--", label="Warning threshold")
            axis.axhline(0, color="#C6D2DF", lw=1)
            if name == "autoencoder":
                axis.set_xscale("log")
            axis.grid(True)
            axis.set(title=DETECTOR_LABELS[name], xlabel="Raw anomaly score")
            axis.legend(fontsize=8, frameon=False, loc="lower right")
        np.atleast_1d(axes)[0].set_ylabel("GRU error, prediction − truth (cycles; + = too late)")
        figure.suptitle("FD003 transfer (true RUL ≤ 150): GRU error against anomaly score")
        return save_figure(figure, directory, "anomaly_error_vs_score")


def generate_anomaly_figures(data: DataConfig) -> list[Path]:
    """Draw the three ADR 017 figures from the saved results of ``evaluate_anomaly.py``."""
    metrics = data.metrics_dir()
    ood = json.loads((metrics / "anomaly_ood.json").read_text(encoding="utf-8"))
    health = pd.read_csv(metrics / "anomaly_health_trajectories.csv")
    points = pd.read_csv(metrics / "anomaly_ood_fd003_gru.csv")
    directory = data.figures_dir()
    return [
        health_figure(health, directory),
        warning_rate_figure(ood, directory),
        error_scatter_figure(points, ood, directory),
    ]
