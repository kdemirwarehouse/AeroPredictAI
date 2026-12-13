"""Figures of the ADR 020 maintenance simulator: costs, cost ratios, a timeline, failures.

Colors follow the policy (P1 to P4 each keep one hue in every figure); the references P0 (do
nothing) and P5 (oracle) are neutral. Models differ by marker shape (GRU filled circle, XGBoost
open diamond), never by color alone, and every chart has a legend or direct labels. The
hues were checked with the data-visualization palette validator (the orange is below 3:1
contrast on white, so every mark is also named in a legend or label and the Markdown results
are the table view).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from aeropredict.config import DataConfig
from aeropredict.evaluation.conformal import predict_bounds
from aeropredict.evaluation.plotting import THEME, save_figure
from aeropredict.maintenance import predictions as cache
from aeropredict.maintenance.policies import POLICIES, POLICY_LABELS
from aeropredict.maintenance.simulator import (
    INTERVAL_LEVEL,
    INTERVAL_METHOD,
    MAIN_RATIO,
    calibration_from,
    prepare_cycle_table,
)

SERIES = {"P1": "#257de0", "P2": "#f47230", "P3": "#6a4ce2", "P4": "#008a17"}
REFERENCE = "#666666"
INK, GRID, SURFACE = "#191919", "#e4e4e4", "#ffffff"
MARKERS = {"gru": ("o", "GRU"), "xgboost": ("D", "XGBoost")}
LANES = ("P1", "P2", "P3", "P4", "P5")
RATIO_KEY = str(MAIN_RATIO)  # the key of the main cost ratio in the results JSON


def _style() -> dict:
    return {**THEME, "grid.color": GRID, "grid.linewidth": 0.8, "axes.facecolor": SURFACE}


def _label(policy: str) -> str:
    return f"{policy} {POLICY_LABELS[policy]}"


def _tick(policy: str) -> str:
    """Axis label with the policy id on top and its name wrapped below."""
    return policy + "\n" + POLICY_LABELS[policy].replace(" ", "\n")


def _money_axis(ax, ticks: list[float]) -> None:
    """Plain decimal tick labels on a log axis."""
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()


def _ref_line(ax, y: float, text: str, side: str = "right") -> None:
    """Dashed reference line in the secondary ink, labelled with its name and number."""
    ax.axhline(y, color=REFERENCE, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    x, align = (0.995, "right") if side == "right" else (0.005, "left")
    ax.text(
        x,
        y,
        text,
        transform=ax.get_yaxis_transform(),
        ha=align,
        va="bottom",
        color=REFERENCE,
        fontsize=8.5,
    )


def _dots(ax, entry: dict, ratio: str, positions: dict[str, int]) -> None:
    """Cost per cycle with its 95% interval, GRU as a filled circle and XGBoost as a diamond."""
    offset = {"gru": -0.14, "xgboost": 0.14}
    for model, (marker, _) in MARKERS.items():
        cells = entry[model][ratio]["policies"]
        for policy, x in positions.items():
            if policy == "P1" and model == "xgboost":
                continue  # P1 uses no model: one point
            m = cells[policy]
            xs = x if policy == "P1" else x + offset[model]
            low, high = m["cost_ci"]
            ax.plot([xs, xs], [low, high], color=SERIES[policy], linewidth=2, zorder=3)
            ax.plot(
                xs,
                m["cost_per_cycle"],
                marker=marker,
                markersize=9,
                markerfacecolor=SERIES[policy] if model == "gru" else SURFACE,
                markeredgecolor=SERIES[policy],
                markeredgewidth=2,
                zorder=4,
            )


def cost_by_policy(results: dict, ratio: str = RATIO_KEY) -> Figure:
    """(a) S1 cost per cycle by policy and model, 95% intervals, P0 and P5 as reference lines.

    Left: the whole range on a log axis. Right: a zoom on the policies that sit close to the
    oracle, where the intervals can be read.
    """
    entry = results["scenarios"]["S1"]["models"]
    cells = entry["gru"][ratio]["policies"]
    p0, p5 = cells["P0"], cells["P5"]
    fig, (full, zoom) = plt.subplots(
        1, 2, figsize=(11.2, 4.8), gridspec_kw={"width_ratios": (1.25, 1)}
    )
    _dots(full, entry, ratio, {"P1": 0, "P2": 1, "P3": 2, "P4": 3})
    _ref_line(full, p0["cost_per_cycle"], f"P0 reactive {p0['cost_per_cycle']:.4f}", "left")
    _ref_line(full, p5["cost_per_cycle"], f"P5 oracle {p5['cost_per_cycle']:.4f}", "left")
    full.set_yscale("log")
    _money_axis(full, [0.005, 0.01, 0.02, 0.05])
    full.set_xticks([0, 1, 2, 3], [_tick(p) for p in ("P1", "P2", "P3", "P4")], fontsize=8.5)
    full.set_xlim(-0.6, 3.6)
    full.set_ylim(0.0042, 0.07)
    full.set_ylabel("Cost per cycle (log scale)")
    full.set_title(f"S1 FD001, C_f / C_p = {ratio}: full range")
    full.grid(axis="y")
    low, high = p5["cost_ci"]
    zoom.axhspan(low, high, color=REFERENCE, alpha=0.12, linewidth=0)
    _ref_line(zoom, p5["cost_per_cycle"], f"P5 oracle {p5['cost_per_cycle']:.4f} (band: 95% CI)")
    _dots(zoom, entry, ratio, {"P2": 0, "P3": 1, "P4": 2})
    zoom.set_xticks([0, 1, 2], [_tick(p) for p in ("P2", "P3", "P4")], fontsize=8.5)
    zoom.set_xlim(-0.6, 2.6)
    zoom.set_ylim(0.0044, 0.0062)
    zoom.set_title("Zoom on the model-based policies (linear)")
    zoom.grid(axis="y")
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            markersize=9,
            markerfacecolor=REFERENCE if key == "gru" else SURFACE,
            markeredgecolor=REFERENCE,
            markeredgewidth=2,
            label=name,
        )
        for key, (marker, name) in MARKERS.items()
    ]
    zoom.legend(handles=handles, loc="upper left", frameon=False, ncol=2)
    return fig


def ratio_curves(results: dict) -> Figure:
    """(b) Cost per cycle against C_f / C_p, one line per policy (GRU); S1 and, if run, S2."""
    scenarios = [s for s in ("S1", "S2") if s in results["scenarios"]]
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(5.6 * len(scenarios), 4.6), sharey=True, squeeze=False
    )
    for ax, scenario in zip(axes[0], scenarios, strict=True):
        cells = results["scenarios"][scenario]["models"]["gru"]
        ratios = sorted(cells, key=float)
        x = [float(r) for r in ratios]
        for policy in POLICIES:
            y = [cells[r]["policies"][policy]["cost_per_cycle"] for r in ratios]
            if policy in SERIES:
                # P2 is drawn wide and under P3 so both stay visible where they coincide.
                ax.plot(
                    x,
                    y,
                    color=SERIES[policy],
                    linewidth=5.0 if policy == "P2" else 2,
                    alpha=0.55 if policy == "P2" else 1.0,
                    marker=None if policy == "P2" else "o",
                    markersize=7,
                    markeredgecolor=SURFACE,
                    markeredgewidth=2,
                    label=_label(policy),
                    zorder=2 if policy == "P2" else 3,
                )
            else:
                ax.plot(
                    x,
                    y,
                    color=REFERENCE,
                    linewidth=1.5,
                    linestyle=(0, (6, 4)),
                    label=_label(policy),
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        _money_axis(ax, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
        ax.set_xlabel("C_f / C_p")
        ax.set_title(f"{scenario} {'FD001' if scenario == 'S1' else 'FD003 transfer'}, GRU")
        ax.grid(axis="y")
    axes[0][0].set_ylabel("Cost per cycle (log scale)")
    axes[0][-1].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


def _median_engine(frame: pd.DataFrame) -> int:
    """Engine with the lifetime closest to the median (lowest id on a tie)."""
    life = frame.groupby("unit_id")["lifetime"].first().sort_index()
    gap = (life - life.median()).abs()
    return int(gap[gap == gap.min()].index[0])


def example_engine(scenario: str, outcomes: pd.DataFrame, cycles: pd.DataFrame) -> int:
    """The engine of the timeline, by the rule of ADR 020 (not looked for)."""
    if scenario == "S2":
        fired = outcomes[
            (outcomes["scenario"] == "S2")
            & (outcomes["model"] == "gru")
            & (outcomes["ratio"] == float(MAIN_RATIO))
            & (outcomes["policy"] == "P4")
            & outcomes["fallback"]
        ]
        if len(fired):
            return _median_engine(cycles[cycles["unit_id"].isin(fired["unit_id"])])
    return _median_engine(cycles)


def _bounds(table: pd.DataFrame, unit: int, exclude: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """M4 90% bounds of every cycle of one engine, calibrated on the folds not in ``exclude``."""
    calibration = calibration_from(table, "gru", exclude)
    rows = table[table["unit_id"] == unit]
    lower, upper = predict_bounds(
        calibration, INTERVAL_METHOD, INTERVAL_LEVEL, rows["pred_gru"].to_numpy()
    )
    return lower, upper


def _legend_handles() -> list[Line2D]:
    """Keys of the timeline: the three curves and the three lane markers."""
    ink = {"markeredgecolor": INK, "markerfacecolor": INK, "linestyle": ""}
    return [
        Line2D([], [], color="#9a9a9a", linewidth=1.5, label="true RUL"),
        Line2D([], [], color=INK, linewidth=2, label="GRU estimate"),
        Patch(facecolor=INK, alpha=0.10, label="M4 90% interval"),
        Line2D(
            [],
            [],
            marker="o",
            markersize=8,
            label="decision",
            **{**ink, "markerfacecolor": SURFACE},
        ),
        Line2D([], [], marker="^", markersize=9, label="planned maintenance", **ink),
        Line2D([], [], marker="X", markersize=9, label="failure (no maintenance in time)", **ink),
    ]


def _draw_lanes(lanes, mine: pd.DataFrame, n: int) -> None:
    """One lane per policy: decision (open circle), the wait L, and the outcome marker."""
    for y, policy in enumerate(reversed(LANES)):
        row = mine.loc[policy]
        colour = SERIES.get(policy, REFERENCE)
        decided, maintenance = int(row["decision_cycle"]), int(row["maintenance_cycle"])
        end = maintenance if row["planned"] else n  # a failure ends the lane at the failure cycle
        if decided > 0:
            lanes.plot([decided, end], [y, y], color=colour, linewidth=2, zorder=2)
            lanes.plot(
                decided,
                y,
                marker="o",
                markersize=8,
                markerfacecolor=SURFACE,
                markeredgecolor=colour,
                markeredgewidth=2,
                zorder=3,
            )
        lanes.plot(
            end,
            y,
            marker="^" if row["planned"] else "X",
            markersize=9,
            markerfacecolor=colour,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=4,
        )
    lanes.axvline(n, color=INK, linewidth=1.5)
    lanes.set_yticks(range(len(LANES)), [_label(p) for p in reversed(LANES)], fontsize=8.5)
    lanes.set_ylim(-0.6, len(LANES) - 0.4)
    lanes.set_xlabel("Cycle")
    lanes.grid(axis="x")


def timeline(
    outcomes: pd.DataFrame,
    selections: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    calibration_table: pd.DataFrame,
) -> Figure:
    """(c) One engine per scenario: estimate, M4 band, tau lines, decisions, and the failure."""
    scenarios = [s for s in ("S1", "S2") if s in tables]
    fig = plt.figure(figsize=(7.4 * len(scenarios), 7.0))
    grid = fig.add_gridspec(2, len(scenarios), height_ratios=(3, 1.35), hspace=0.08, wspace=0.55)
    label_box = {"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 1.5}
    for column, scenario in enumerate(scenarios):
        table = tables[scenario]
        unit = example_engine(scenario, outcomes, table)
        rows = table[table["unit_id"] == unit]
        fold = int(rows["fold"].iloc[0])
        if scenario == "S1":
            lower, upper = _bounds(table, unit, {fold})  # calibration without the engine's fold
        else:
            lower, upper = _bounds_target(rows, calibration_table)
        n = int(rows["lifetime"].iloc[0])
        cycle = rows["cycle"].to_numpy()
        top = fig.add_subplot(grid[0, column])
        top.plot(cycle, rows["true_rul"], color="#9a9a9a", linewidth=1.5)
        top.fill_between(cycle, lower, upper, color=INK, alpha=0.10, linewidth=0)
        top.plot(cycle, rows["pred_gru"], color=INK, linewidth=2)
        pick = selections[
            (selections["scenario"] == scenario)
            & (selections["model"] == "gru")
            & (selections["ratio"] == float(MAIN_RATIO))
            & (selections["fold"] == fold)
        ].set_index("policy")
        for policy, what in (("P2", "estimate"), ("P3", "lower bound")):
            tau = float(pick.loc[policy, "parameter"])
            top.axhline(tau, color=SERIES[policy], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
            top.text(
                0.01,
                tau,
                f"{policy} tau = {tau:.0f} on the {what}",
                transform=top.get_yaxis_transform(),
                va="bottom",
                fontsize=8.5,
                color=INK,
                bbox=label_box,
            )
        top.axvline(n, color=INK, linewidth=1.5)
        top.text(
            n,
            1.0,
            "failure ",
            transform=top.get_xaxis_transform(),
            va="top",
            ha="right",
            fontsize=8.5,
            bbox=label_box,
        )
        top.set_ylim(bottom=0)
        top.set_xlim(0, n * 1.04)
        top.set_ylabel("RUL (cycles)")
        top.set_title(f"{scenario}: engine {unit}, lifetime {n} cycles")
        top.tick_params(labelbottom=False)
        top.grid(axis="y")
        lanes = fig.add_subplot(grid[1, column], sharex=top)
        mine = outcomes[
            (outcomes["scenario"] == scenario)
            & (outcomes["model"] == "gru")
            & (outcomes["ratio"] == float(MAIN_RATIO))
            & (outcomes["unit_id"] == unit)
        ].set_index("policy")
        _draw_lanes(lanes, mine, n)
    fig.legend(
        handles=_legend_handles(),
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.subplots_adjust(bottom=0.13)
    return fig


def _bounds_target(rows: pd.DataFrame, calibration_table: pd.DataFrame):
    """M4 bounds of target-scenario rows from the calibration of all source folds."""
    calibration = calibration_from(calibration_table, "gru", set())
    return predict_bounds(calibration, INTERVAL_METHOD, INTERVAL_LEVEL, rows["pred_gru"].to_numpy())


def failure_share(results: dict, ratio: str = RATIO_KEY) -> Figure:
    """(d) Share of engines that fail, per policy: S1 (solid) against S2 (hatched)."""
    scenarios = [s for s in ("S1", "S2") if s in results["scenarios"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    width = 0.36
    for ax, model in zip(axes, MARKERS, strict=True):
        for k, scenario in enumerate(scenarios):
            cells = results["scenarios"][scenario]["models"][model][ratio]["policies"]
            for x, policy in enumerate(POLICIES):
                m = cells[policy]
                value = 100 * m["failure_rate"]
                low, high = (100 * v for v in m["failure_ci"])
                colour = SERIES.get(policy, REFERENCE)
                position = x + (k - (len(scenarios) - 1) / 2) * (width + 0.04)
                ax.bar(
                    position,
                    value,
                    width,
                    color=colour if k == 0 else SURFACE,
                    edgecolor=colour,
                    linewidth=1.5,
                    hatch=None if k == 0 else "////",
                    zorder=2,
                )
                ax.plot([position, position], [low, high], color=INK, linewidth=1.5, zorder=3)
                ax.text(
                    position,
                    min(high, 100) + 1.5,
                    f"{value:.0f}",
                    ha="center",
                    fontsize=8,
                    color=INK,
                )
        ax.set_xticks(range(len(POLICIES)), [_tick(p) for p in POLICIES], fontsize=8.5)
        ax.set_title(f"{MARKERS[model][1]}, C_f / C_p = {ratio}")
        ax.set_ylim(0, 112)
        ax.grid(axis="y")
    axes[0].set_ylabel("Engines that fail (%)")
    axes[1].legend(
        handles=[
            Patch(facecolor=REFERENCE, label="S1 FD001"),
            Patch(facecolor=SURFACE, edgecolor=REFERENCE, hatch="////", label="S2 FD003 transfer"),
        ],
        frameon=False,
        loc="upper right",
    )
    return fig


def generate_maintenance_figures(data: DataConfig) -> list[Path]:
    """Write the four figures of ADR 020 from the saved results and caches."""
    metrics = data.metrics_dir()
    results = json.loads((metrics / "maintenance_results.json").read_text(encoding="utf-8"))
    outcomes = pd.read_csv(metrics / "maintenance_outcomes.csv")
    selections = pd.read_csv(metrics / "maintenance_selections.csv")
    s1 = prepare_cycle_table(pd.read_csv(metrics / cache.CACHE_NAME))
    tables = {"S1": s1}
    target = metrics.parent / "FD003" / cache.CACHE_NAME
    if "S2" in results["scenarios"] and target.is_file():
        tables["S2"] = prepare_cycle_table(pd.read_csv(target))
    out = data.figures_dir()
    paths = []
    with plt.rc_context(_style()):
        for name, figure in (
            ("maintenance_cost_s1", cost_by_policy(results)),
            ("maintenance_ratio_curves", ratio_curves(results)),
            ("maintenance_timeline", timeline(outcomes, selections, tables, s1)),
            ("maintenance_failure_share", failure_share(results)),
        ):
            paths.append(save_figure(figure, out, name))
    return paths
