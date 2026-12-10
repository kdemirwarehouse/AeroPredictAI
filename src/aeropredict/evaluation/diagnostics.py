"""Generate evaluation visuals directly from recorded endpoint predictions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from aeropredict.config import DataConfig
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure

DISPLAY = {
    "dummy": "Dummy",
    "linear_regression": "Linear regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}


def _winner_figures(winner: pd.DataFrame, directory: Path, caption: str) -> list[Path]:
    figure, axis = plt.subplots(figsize=(6, 6), layout="constrained")
    limit = max(winner["rul"].max(), winner["predicted_rul"].max())
    axis.plot([0, limit], [0, limit], color="#778899", linestyle="--", label="Perfect estimate")
    axis.scatter(winner["rul"], winner["predicted_rul"], color=PALETTE[0], alpha=0.75)
    axis.set(
        title=f"{caption} · Actual vs. predicted RUL",
        xlabel="Actual cycles",
        ylabel="Predicted cycles",
        aspect="equal",
    )
    axis.legend()
    actual = save_figure(figure, directory, "actual_vs_predicted_rul")

    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.hist(-winner["error"], bins=20, color=PALETTE[0])
    axis.axvline(0, color="#778899", linestyle="--")
    axis.set(
        title=f"{caption} · Residual distribution",
        xlabel="Actual minus predicted cycles",
        ylabel="Test engines",
    )
    residual = save_figure(figure, directory, "residual_distribution")

    figure, axis = plt.subplots(figsize=(13, 4), layout="constrained")
    axis.vlines(winner["unit_id"], winner["rul"], winner["predicted_rul"], color="#BBC9D5")
    axis.plot(winner["unit_id"], winner["rul"], ".", color=PALETTE[1], label="Actual")
    axis.plot(winner["unit_id"], winner["predicted_rul"], ".", color=PALETTE[2], label="Predicted")
    axis.set(
        title=f"{caption} · RUL by test engine", xlabel="NASA engine ID", ylabel="Remaining cycles"
    )
    axis.legend()
    per_engine = save_figure(figure, directory, "per_engine_rul_prediction")

    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    errors = winner.sort_values("error")["error"].to_numpy()
    axis.bar(np.arange(len(errors)), errors, color=np.where(errors > 0, PALETTE[2], PALETTE[1]))
    axis.axhline(0, color="#778899", linewidth=1)
    axis.set(
        title=f"{caption} · Signed test errors",
        xlabel="Test engines ordered by signed error",
        ylabel="Predicted minus actual cycles",
    )
    for status, mask, color in (
        ("Overestimated", errors > 0, PALETTE[2]),
        ("Underestimated", errors < 0, PALETTE[1]),
    ):
        axis.scatter([], [], color=color, label=f"{status} ({np.count_nonzero(mask)})")
    axis.legend()
    signed = save_figure(figure, directory, "overestimation_vs_underestimation")
    return [actual, residual, per_engine, signed]


def generate_evaluation_figures(data: DataConfig) -> list[Path]:
    """Render the four-model comparison and frozen winner diagnostics."""
    output = data.metrics_dir()
    directory = data.figures_dir()
    summary = json.loads((output / "baseline_summary.json").read_text(encoding="utf-8"))
    name = summary["winner"]["model"]
    caption = f"{data.subset} · {DISPLAY[name]}"
    tests = pd.read_csv(output / "official_test_predictions.csv")
    winner = tests.loc[tests["model"].eq(name)]
    with plt.rc_context(THEME):
        paths = _winner_figures(winner, directory, caption)

        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        for (model, predictions), color in zip(tests.groupby("model"), PALETTE, strict=True):
            errors = np.sort(predictions["error"].abs().to_numpy())
            fraction = np.arange(1, len(errors) + 1) / len(errors)
            axis.step(errors, fraction, where="post", color=color, label=DISPLAY[model])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set(
            title=f"{data.subset} · Absolute prediction error distribution",
            xlabel="Absolute error (cycles)",
            ylabel="Fraction of test engines",
        )
        axis.legend()
        paths.append(save_figure(figure, directory, "prediction_error_distribution"))

        figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, layout="constrained")
        validation_n = len(summary["validation_endpoints"])
        test_n = summary["official_test_engines"]
        for key, title, axis, color in zip(
            ("validation", "official_test"),
            (f"Validation · {validation_n} endpoints", f"NASA test · {test_n} endpoints"),
            axes,
            PALETTE,
            strict=False,
        ):
            scores = pd.DataFrame(summary[key]).iloc[::-1]
            bars = axis.barh(scores["model"].map(DISPLAY), scores["rmse"], color=color)
            axis.bar_label(bars, fmt="%.1f", padding=3)
            axis.margins(x=0.20)
            axis.set(title=title, xlabel="RMSE (cycles)")
            axis.grid(axis="x")
        figure.suptitle(f"{data.subset} · Baseline model comparison", fontsize=15)
        paths.append(save_figure(figure, directory, "model_comparison"))

        importance = pd.read_csv(output / "sensor_importance.csv").head(12).iloc[::-1]
        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        axis.barh(
            importance["group"].str.replace("_", " "),
            importance["rmse_increase"],
            xerr=importance["std"],
            color=PALETTE[0],
            ecolor="#536779",
            capsize=2,
        )
        axis.axvline(0, color="#778899", linewidth=1)
        axis.set(
            title=f"{caption} · Validation sensor importance",
            xlabel="RMSE increase after grouped permutation (cycles)",
        )
        paths.append(save_figure(figure, directory, "feature_importance"))
    return paths
