"""Plot the saved FD001 cost-ranking and planning-time results (ADR 022)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.plotting import save_figure
from aeropredict.maintenance.cost_report import LABELS, LEADS, primary_rows
from aeropredict.maintenance.simulator import MAIN_RATIO


def _scatter(rows: pd.DataFrame, x: str, xlabel: str, output: Path, name: str) -> Path:
    """Draw labeled families and the paired-study marginal intervals."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    rows = rows.sort_values(x)
    ax.errorbar(
        rows[x],
        rows["cost_per_cycle"],
        yerr=[
            (rows["cost_per_cycle"] - rows["cost_ci_low"]).clip(lower=0),
            (rows["cost_ci_high"] - rows["cost_per_cycle"]).clip(lower=0),
        ],
        fmt="o",
        color="#266b82",
        ecolor="#8fadb6",
        capsize=3,
    )
    ax.set(
        title="FD001 prediction error and maintenance cost",
        xlabel=xlabel,
        ylabel="P2 cost per cycle (L = 10, failure cost ratio = 10)",
    )
    ax.margins(x=0.19, y=0.16)
    ax.grid(axis="y", alpha=0.22)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []
    for row in rows.to_dict("records"):
        label = ax.annotate(
            LABELS[row["model"]],
            (row[x], row["cost_per_cycle"]),
            xytext=(8, 7),
            textcoords="offset points",
            fontsize=9,
        )
        for offset in (7, -11, 18, -22, 29, -34):
            label.set_position((8, offset))
            area = label.get_window_extent(renderer).expanded(1.08, 1.15)
            if not any(area.overlaps(other) for other in placed):
                break
        placed.append(area)
    return save_figure(fig, output, name)


def _planning(table: pd.DataFrame, output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    data = table[table["ratio"].eq(MAIN_RATIO)]
    models = data[data["policy"].eq("P2") & data["cost_rank"].notna()]
    for model, rows in models.groupby("model"):
        rows = rows.sort_values("lead")
        ax.plot(rows["lead"], rows["cost_per_cycle"], marker="o", label=LABELS[model])
    for policy, label in (("P1", "Fixed schedule"), ("P5", "Oracle")):
        rows = data[data["policy"].eq(policy)].sort_values("lead")
        ax.plot(rows["lead"], rows["cost_per_cycle"], linestyle="--", label=label)
    ax.set(
        title="FD001 maintenance cost by planning time",
        xlabel="Planning time L (cycles)",
        ylabel="Cost per cycle (failure cost ratio = 10)",
        xticks=LEADS,
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    return save_figure(fig, output, "cost_ranking_planning_time")


def generate_cost_figures(data: DataConfig) -> list[Path]:
    """Render the two error-versus-cost plots and the planning-time comparison."""
    table = pd.read_csv(data.metrics_dir() / "cost_ranking.csv")
    rows = primary_rows(table).dropna(subset=["cost_rank"])
    output = data.figures_dir()
    return [
        _scatter(
            rows, "cv_rmse", "CV RMSE at true RUL ≤ 150 (cycles)", output, "cost_ranking_cv_rmse"
        ),
        _scatter(
            rows,
            "near_failure_rmse",
            "CV RMSE at true RUL < 30 (cycles)",
            output,
            "cost_ranking_near_failure_rmse",
        ),
        _planning(table, output),
    ]
