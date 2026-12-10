"""Compute diagnostics and visuals on the official training partition."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import SENSORS, SETTINGS, load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.data.splitting import split_engines
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure
from aeropredict.features.engineering import sensor_profile
from aeropredict.utils.logger import write_json


def fitting_history(data: DataConfig, config: TrainingConfig) -> pd.DataFrame:
    """Reconstruct the same fitting engine population used for model development."""
    train_path = raw_paths(data.raw_dir, data.subset)[0]
    fitting, _ = split_engines(
        load_observations(train_path), config.validation_fraction, config.seed
    )
    return add_training_rul(fitting, config.rul_cap)


def _outliers(frame: pd.DataFrame, threshold: float = 1.5) -> pd.DataFrame:
    numeric = frame[[*SENSORS, *SETTINGS]]
    quartiles = numeric.quantile([0.25, 0.75])
    first, third = quartiles.loc[0.25], quartiles.loc[0.75]
    width = third - first
    flags = numeric.lt(first - threshold * width) | numeric.gt(third + threshold * width)
    valid = width.gt(0)
    return pd.DataFrame(
        {
            "iqr": width,
            "assessed": valid,
            "outlier_count": flags.sum().where(valid).astype("Int64"),
            "outlier_fraction": flags.mean().where(valid),
        }
    ).sort_values("outlier_fraction", ascending=False)


def _distribution_plots(
    frame: pd.DataFrame, profile: pd.DataFrame, subset: str, directory: Path
) -> None:
    figure, axes = plt.subplots(5, 5, figsize=(14, 10), layout="constrained")
    figure.suptitle(f"{subset} · Sensor and operating setting distributions", fontsize=16)
    for column, axis in zip([*SENSORS, *SETTINGS], axes.flat, strict=False):
        axis.hist(frame[column], bins=25, color=PALETTE[0])
        axis.set_title(column.replace("_", " "))
        axis.tick_params(labelsize=8)
    axes.flat[-1].set_axis_off()
    save_figure(figure, directory, "sensor_and_setting_distributions")

    figure, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    colors = profile["status"].map(
        dict(zip(("retained", "near_constant", "constant"), PALETTE, strict=False))
    )
    # Exact constants are marked at zero even where floating subtraction leaves roundoff.
    variance = profile["relative_std"].where(profile["status"].ne("constant"), 0)
    axis.bar(variance.index.str.removeprefix("sensor_"), variance, color=colors)
    axis.set(
        yscale="symlog",
        title=f"{subset} · Sensor variation and filtering",
        xlabel="Sensor number",
        ylabel="Standard deviation / max absolute value",
    )
    for status, color in zip(("Retained", "Near constant", "Constant"), PALETTE, strict=False):
        axis.scatter([], [], color=color, label=status)
    axis.legend()
    save_figure(figure, directory, "sensor_variation")


def _correlation_plots(
    frame: pd.DataFrame, columns: list[str], subset: str, directory: Path
) -> pd.DataFrame:
    varying = [name for name in columns if frame[name].nunique() > 1]
    correlation = frame[varying].corr()
    labels = [name.replace("sensor_", "S").replace("setting_", "Op ") for name in varying]
    figure, axes = plt.subplots(
        1, 2, figsize=(15, 7), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1]}
    )
    heatmap = axes[0].imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        yticklabels=labels,
        title="Sensor and setting correlation",
    )
    axes[0].set_xticklabels(labels, rotation=55, ha="right")
    figure.colorbar(heatmap, ax=axes[0], label="Pearson r", shrink=0.7)

    targets = ["rul_linear", "rul_piecewise"]
    sensor_columns = [name for name in varying if name in SENSORS]
    association = frame[[*sensor_columns, *targets]].corr().loc[sensor_columns, targets]
    association = association.loc[association["rul_linear"].abs().sort_values().index]
    association.rename(columns={"rul_linear": "Linear", "rul_piecewise": "Piecewise"}).plot.barh(
        ax=axes[1],
        color=PALETTE[:2],
        xlabel="Pearson r",
        ylabel="",
        xlim=(-1, 1),
        title="Sensor association with RUL",
    )
    figure.suptitle(f"{subset} · Fitting engines", fontsize=16)
    save_figure(figure, directory, "correlation_and_rul")
    return association


def _trajectory_plots(
    frame: pd.DataFrame, association: pd.DataFrame, subset: str, directory: Path
) -> list[int]:
    lifetimes = frame.groupby("unit_id")["cycle"].max().sort_values(kind="stable")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].hist(lifetimes, bins=15, color=PALETTE[0])
    axes[0].set(title="Run-to-failure lifetime", xlabel="Cycles", ylabel="Engines")
    positions = np.rint(np.array([0.25, 0.5, 0.75]) * (len(lifetimes) - 1)).astype(int)
    chosen = lifetimes.iloc[positions].index.unique().tolist()
    example = frame.loc[frame["unit_id"].eq(chosen[len(chosen) // 2])]
    for target, label, color in zip(
        ("linear", "piecewise"), ("Linear", "Piecewise"), PALETTE, strict=False
    ):
        axes[1].plot(example["cycle"], example[f"rul_{target}"], label=label, color=color)
    axes[1].set(
        title=f"RUL label comparison · Engine {example['unit_id'].iat[0]}",
        xlabel="Cycle",
        ylabel="Remaining cycles",
    )
    axes[1].legend()
    figure.suptitle(f"{subset} · Lifetimes and RUL supervision", fontsize=15)
    save_figure(figure, directory, "lifetimes_and_rul_targets")

    strongest = association.tail(3).index.tolist()[::-1]
    figure, axes = plt.subplots(
        len(strongest), 2, figsize=(13, 8), squeeze=False, layout="constrained"
    )
    for sensor, (axis, normalized) in zip(strongest, axes, strict=True):
        for engine, color in zip(chosen, PALETTE, strict=False):
            sample = frame.loc[frame["unit_id"].eq(engine)]
            label = f"Engine {engine}"
            axis.plot(sample["cycle"], sample[sensor], alpha=0.2, color=color)
            smoothed = sample[sensor].rolling(10, min_periods=1).mean()
            axis.plot(sample["cycle"], smoothed, color=color, label=label)
            normalized.plot(sample["cycle"] / lifetimes.loc[engine], smoothed, color=color)
        axis.set(ylabel=sensor.replace("_", " "))
        normalized.set(ylabel=sensor.replace("_", " "))
    axes[0, 0].set_title("Observed cycle · raw and trailing mean")
    axes[0, 1].set_title("Fraction of complete lifetime · trailing mean")
    axes[-1, 0].set_xlabel("Observed cycle")
    axes[-1, 1].set_xlabel("Fraction of lifetime")
    axes[0, 0].legend(ncols=3, fontsize=8)
    figure.suptitle(f"{subset} · Degradation trajectories across engines", fontsize=16)
    save_figure(figure, directory, "sensor_trajectories")
    return chosen


def generate_eda(data: DataConfig, config: TrainingConfig) -> dict:
    """Persist EDA tables and figures using only the fitting engine population."""
    frame = fitting_history(data, config)
    profile = sensor_profile(frame, config.relative_std_threshold)
    kept = profile.index[profile["status"].eq("retained")].tolist()
    outliers = _outliers(frame)
    directory = data.figures_dir()
    with plt.rc_context(THEME):
        _distribution_plots(frame, profile, data.subset, directory)
        association = _correlation_plots(frame, [*kept, *SETTINGS], data.subset, directory)
        engines = _trajectory_plots(frame, association, data.subset, directory)
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ranked = outliers["outlier_fraction"].dropna().sort_values()
        ax.barh(ranked.index.str.replace("_", " "), ranked * 100, color=PALETTE[2])
        ax.set(
            title=f"{data.subset} · Potential outliers by channel (1.5 × IQR)",
            xlabel="Flagged observations (%)",
        )
        ax.grid(axis="x")
        save_figure(fig, directory, "potential_outliers")

    lifetimes = frame.groupby("unit_id")["cycle"].max()
    summary = {
        "fitting_rows": len(frame),
        "fitting_engines": len(lifetimes),
        "lifetime_cycles": {
            "min": int(lifetimes.min()),
            "median": float(lifetimes.median()),
            "max": int(lifetimes.max()),
        },
        "trajectory_examples": engines,
        "missing_by_column": frame.isna().sum().to_dict(),
        "settings_unique_counts": frame[list(SETTINGS)].nunique().to_dict(),
        "dropped_sensors": profile.loc[profile["status"].ne("retained"), "status"].to_dict(),
        "rul_cap": config.rul_cap,
        "rows_above_cap": int(frame["rul_linear"].gt(config.rul_cap).sum()),
        "rul_cap_fraction": float(frame["rul_linear"].gt(config.rul_cap).mean()),
    }
    output = data.metrics_dir()
    write_json(output / "eda_summary.json", summary)
    frame.describe().T.to_csv(output / "eda_descriptive_statistics.csv")
    profile.to_csv(output / "eda_sensor_variance.csv")
    association.to_csv(output / "eda_sensor_rul_correlation.csv")
    outliers.to_csv(output / "eda_potential_outliers.csv")
    return summary
