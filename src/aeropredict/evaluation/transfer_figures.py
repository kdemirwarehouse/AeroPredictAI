"""Figures for the FD001 to FD003 transfer: RMSE per family and GRU error by inferred cluster."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure


def rmse_figure(card: dict, directory: Path) -> Path:
    """In-domain and transfer RMSE per family, mean over folds with a one-std bar."""
    families = list(card["families"])
    rows = [card["families"][f] for f in families]
    positions = np.arange(len(families))
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for shift, key, color, label in (
            (-0.12, "in_domain", PALETTE[0], f"In-domain ({card['target']} CV)"),
            (0.12, "transfer", PALETTE[2], f"Transfer (fitted on {card['source']})"),
        ):
            axis.errorbar(
                [r[f"{key}_fold_rmse_mean"] for r in rows],
                positions + shift,
                xerr=[r[f"{key}_fold_rmse_std"] for r in rows],
                fmt="o",
                color=color,
                capsize=3,
                label=label,
            )
        for position, row in zip(positions, rows, strict=True):
            axis.annotate(
                f"{row['penalty']:+.1f} [{row['penalty_ci_low']:+.1f}, {row['penalty_ci_high']:+.1f}]",
                (
                    max(row["transfer_fold_rmse_mean"], row["in_domain_fold_rmse_mean"]) + 2.5,
                    position,
                ),
                va="center",
                fontsize=8,
            )
        axis.set_yticks(positions, [f.upper() for f in families])
        axis.invert_yaxis()
        axis.grid(axis="x")
        axis.set(
            title=f"{card['source']} to {card['target']} · RMSE at true RUL ≤ {card['selection_max_rul']}",
            xlabel="RMSE (cycles), mean ± std over folds; annotation: pooled penalty and 95% CI",
        )
        axis.legend(loc="lower right", fontsize=8)
        return save_figure(figure, directory, "transfer_rmse")


def cluster_error_figure(
    predictions: pd.DataFrame, clusters: pd.DataFrame, description: dict, directory: Path
) -> Path:
    """GRU transfer error (prediction − truth) against true RUL, coloured by inferred cluster."""
    gru = predictions[(predictions["model"] == "gru") & (predictions["true_rul"] <= 150)]
    frame = gru.merge(clusters[["unit_id", "cluster"]], on="unit_id")
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(8.5, 5), layout="constrained")
        for color, (name, group) in zip(PALETTE, frame.groupby("cluster"), strict=False):
            bias = (group["predicted_rul"] - group["true_rul"]).mean()
            axis.scatter(
                group["true_rul"],
                group["predicted_rul"] - group["true_rul"],
                s=9,
                alpha=0.45,
                color=color,
                label=f"Inferred cluster {name} ({group['unit_id'].nunique()} engines, bias {bias:+.1f})",
            )
        axis.axhline(0, color="#14283C", lw=1)
        axis.set(
            title="GRU transfer error by inferred end-of-life cluster "
            f"(silhouette {description['silhouette']:.2f}; not fault types)",
            xlabel="True RUL (cycles)",
            ylabel="Prediction − truth (cycles); above 0 = predicted too late",
        )
        axis.grid(axis="y")
        axis.legend(loc="upper left", fontsize=8)
        return save_figure(figure, directory, "transfer_gru_error_by_cluster")


def generate_transfer_figures(target: DataConfig) -> list[Path]:
    """Render both figures from the saved transfer card, predictions, and cluster table."""
    out = target.metrics_dir()
    card = json.loads((out / "transfer_card.json").read_text(encoding="utf-8"))
    figures = [rmse_figure(card, target.figures_dir())]
    if "clusters" in card and "gru" in card["families"]:
        figures.append(
            cluster_error_figure(
                pd.read_csv(out / "transfer_predictions.csv"),
                pd.read_csv(out / "transfer_clusters.csv"),
                card["clusters"]["description"],
                target.figures_dir(),
            )
        )
    return figures
