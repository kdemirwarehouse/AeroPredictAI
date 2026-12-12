"""Figure for the zero-shot trial: HI history, threshold, forecast band, and failure moment."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.evaluation.cross_validation import protocol_folds
from aeropredict.evaluation.plotting import PALETTE, THEME, save_figure
from aeropredict.zeroshot.evaluation import ZS_PREFIX
from aeropredict.zeroshot.forecasters import LEVELS, make_forecaster
from aeropredict.zeroshot.health_index import HealthIndex
from aeropredict.zeroshot.rul import HORIZON, rul_from_quantiles


def best_foundation_model(data: DataConfig) -> str:
    """Name (without prefix) of the foundation model with the lowest main RMSE in the report."""
    report = json.loads((data.metrics_dir() / "zeroshot_report.json").read_text(encoding="utf-8"))
    rows = [r for r in report["errors"] if r["model"] != f"{ZS_PREFIX}hi_linear"]
    return min(rows, key=lambda r: r["rmse_main"])["model"].removeprefix(ZS_PREFIX)


def generate_zeroshot_figures(data: DataConfig, config: TrainingConfig) -> list[Path]:
    """Plot three validation engines of fold 0 (shortest, median, and longest lifetime).

    Each panel shows the smoothed HI up to the cutoff (solid) and after it (faint), the failure
    threshold, the best foundation model's median forecast with its 10-90% band, and the true
    failure cycle. The cutoff is the scored cutoff whose true RUL is closest to 60.
    """
    train = add_training_rul(
        load_observations(raw_paths(data.raw_dir, data.subset)[0]), config.rul_cap
    )
    fold = next(protocol_folds(train, config))
    index = HealthIndex().fit(fold.fitting, config)
    series = index.transform(fold.validation)
    lifetime = series.groupby("unit_id")["cycle"].max().sort_values()
    units = [lifetime.index[0], lifetime.index[len(lifetime) // 2], lifetime.index[-1]]
    name = best_foundation_model(data)
    forecaster = make_forecaster(name)
    points = fold.endpoints
    with plt.rc_context(THEME):
        figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained", sharey=True)
        for axis, unit in zip(axes, units, strict=True):
            mine = points.loc[points["unit_id"] == unit]
            cutoff = int(mine.loc[(mine["rul"] - 60).abs().idxmin(), "cycle"])
            engine = series.loc[series["unit_id"] == unit]
            past = engine.loc[engine["cycle"] <= cutoff]
            covariates = [past[index.sensors].to_numpy()]
            paths = forecaster.forecast([past["hi"].to_numpy()], HORIZON, covariates)
            result = rul_from_quantiles(paths, LEVELS, index.threshold_)
            steps = cutoff + np.arange(1, HORIZON + 1)
            failure = int(lifetime.loc[unit])
            axis.plot(engine["cycle"], engine["hi"], color=PALETTE[1], alpha=0.25, lw=1.5)
            axis.plot(past["cycle"], past["hi"], color=PALETTE[1], lw=2, label="Smoothed HI")
            axis.fill_between(
                steps, paths[0, :, 0], paths[0, :, 2], color=PALETTE[0], alpha=0.2, label="10-90%"
            )
            axis.plot(steps, paths[0, :, 1], color=PALETTE[0], lw=2, label=f"{name} median")
            axis.axhline(index.threshold_, color=PALETTE[2], ls="--", label="Failure threshold")
            axis.axvline(failure, color="#14283C", lw=1.5, label="True failure")
            axis.axvline(cutoff, color="#7B8A99", ls=":", lw=1.2)
            axis.set(
                title=f"Engine {unit} · cutoff {cutoff} · true RUL {failure - cutoff}\n"
                f"predicted {int(result['rul'][0])} "
                f"[{int(result['rul_lo'][0])}, {int(result['rul_hi'][0])}]",
                xlabel="Cycle",
                xlim=(0, min(failure + 60, cutoff + HORIZON)),
            )
            axis.title.set_fontsize(10)
            axis.title.set_fontsize(10)
            axis.grid(axis="y")
        axes[0].set_ylabel("Health index")
        axes[0].legend(loc="lower left", fontsize=8)
        return [save_figure(figure, data.figures_dir(), "zeroshot_examples")]
