"""Cost ranking, paired engine intervals, and sensitivity reports for ADR 022."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from aeropredict.maintenance.analysis import BOOTSTRAP_SEED, RESAMPLES, bootstrap_draws, interval
from aeropredict.maintenance.cost_predictions import VARIANTS, save_csv, save_json
from aeropredict.maintenance.policies import LEAD
from aeropredict.maintenance.simulator import MAIN_RATIO, RATIOS, crossfit_s1, prepare_cycle_table

LEADS = (5, 10, 20, 30)
LABELS = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "cnn_v2": "CNN v2",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "patchtst": "PatchTST",
    "dummy": "Dummy",
    "reference": "Reference",
}


def _records(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.to_json(orient="records", double_precision=15))


def _cost_result(frame: pd.DataFrame, draws: np.ndarray) -> tuple[dict, np.ndarray]:
    """Sum engine costs and cycles first, then take their ratio."""
    costs, cycles = frame["cost"].to_numpy(), frame["cycles"].to_numpy()
    sampled = np.einsum("ij,j->i", draws, costs) / np.einsum("ij,j->i", draws, cycles)
    lo, hi = interval(sampled)
    planned = frame["planned"]
    return {
        "cost_per_cycle": float(costs.sum() / cycles.sum()),
        "cost_ci_low": lo,
        "cost_ci_high": hi,
        "failures": int((~planned).sum()),
        "wasted_life": float(frame.loc[planned, "wasted"].mean()) if planned.any() else None,
        "fallback_share": float(frame["fallback"].mean()),
    }, sampled


def rank_outcomes(outcomes: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Pool outcomes and compare candidates with the GRU on identical engine resamples."""
    draws = bootstrap_draws(outcomes["unit_id"].nunique())
    records = []
    for (lead, ratio, policy), cell in outcomes.groupby(["lead", "ratio", "policy"]):
        if policy == "P0":
            continue
        groups = {model: frame.sort_values("unit_id") for model, frame in cell.groupby("model")}
        gru = groups["gru"]
        gru_result, gru_sample = _cost_result(gru, draws)
        for model, frame in groups.items():
            if not np.array_equal(frame["unit_id"], gru["unit_id"]):
                raise ValueError("Cost comparisons must use the same engines")
            if policy in ("P1", "P5") and model != "gru":
                continue
            stats, sampled = (
                (gru_result, gru_sample) if model == "gru" else _cost_result(frame, draws)
            )
            row = {"lead": lead, "ratio": ratio, "policy": policy, "model": model, **stats}
            if policy in ("P2", "P4") and model != "dummy":
                lo, hi = interval(sampled - gru_sample)
                row.update(
                    gru_difference=stats["cost_per_cycle"] - gru_result["cost_per_cycle"],
                    gru_ci_low=lo,
                    gru_ci_high=hi,
                )
            if policy in ("P1", "P5"):
                row["model"] = "reference"
            records.append(row)
    result = pd.DataFrame.from_records(records).merge(
        scores, on="model", how="left", validate="many_to_one"
    )
    candidates = result["model"].ne("dummy") & result["policy"].isin(["P2", "P4"])
    result.loc[candidates, "cost_rank"] = (
        result.loc[candidates]
        .groupby(["policy", "lead", "ratio"])["cost_per_cycle"]
        .rank(method="average")
    )
    return result.sort_values(["policy", "lead", "ratio", "cost_rank", "model"], ignore_index=True)


def primary_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return the primary P2 comparison, followed by the Dummy reference."""
    return table[table["lead"].eq(LEAD) & table["ratio"].eq(MAIN_RATIO) & table["policy"].eq("P2")]


def _spearman(left: pd.Series, right: pd.Series) -> float | None:
    if left.nunique() < 2 or right.nunique() < 2:
        return None
    return float(left.rank().corr(right.rank()))


def study_summary(table: pd.DataFrame) -> dict:
    """Compute the pre-registered cost correlations, order changes, and cost spread."""
    primary = primary_rows(table)
    candidates = table[table["cost_rank"].notna() & table["policy"].eq("P2")]
    main = primary[primary["cost_rank"].notna()]
    grid = []
    for (lead, ratio), frame in candidates.groupby(["lead", "ratio"]):
        order = [[str(model) for model in tied["model"]] for _, tied in frame.groupby("cost_rank")]
        grid.append(
            {
                "lead": int(lead),
                "ratio": int(ratio),
                "order": order,
                "spread": float(frame["cost_per_cycle"].max() - frame["cost_per_cycle"].min()),
            }
        )
    main_order = next(
        cell["order"] for cell in grid if cell["lead"] == LEAD and cell["ratio"] == MAIN_RATIO
    )
    for cell in grid:
        cell["order_changed_from_main"] = cell["order"] != main_order
    correlations = {
        "overall_rmse": _spearman(main["cv_rmse"], main["cost_per_cycle"]),
        "near_failure_rmse": _spearman(main["near_failure_rmse"], main["cost_per_cycle"]),
        "families": len(main),
    }
    return {
        "primary": _records(primary),
        "correlations": correlations,
        "sensitivity": grid,
        "day6_candidates": main.loc[main["gru_ci_high"].lt(0), "model"].tolist(),
    }


def _span(value, low, high, digits=5) -> str:
    return "—" if pd.isna(value) else f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def primary_markdown(rows: list[dict]) -> str:
    """Format the main P2 table, shared by the local report and the PR."""
    lines = [
        "| Family | CV RMSE ≤150 | RMSE 0–30 | Cost/cycle [95% CI] | Failures | Wasted life | Δ GRU [95% CI] | Rank |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        cost = _span(row["cost_per_cycle"], row["cost_ci_low"], row["cost_ci_high"])
        delta = _span(row["gru_difference"], row["gru_ci_low"], row["gru_ci_high"])
        wasted = "—" if row["wasted_life"] is None else f"{row['wasted_life']:.1f}"
        rank = "—" if row["cost_rank"] is None else f"{row['cost_rank']:g}"
        lines.append(
            f"| {LABELS[row['model']]} | {row['cv_rmse']:.2f} | {row['near_failure_rmse']:.2f} "
            f"| {cost} | {row['failures']} | {wasted} | {delta} | {rank} |"
        )
    return "\n".join(lines)


def _sensitivity_table(table: pd.DataFrame, columns: str) -> str:
    pivot = table.pivot(index="model", columns=columns, values="cost_per_cycle")
    values = list(pivot.columns)
    lines = [
        "| Family | " + " | ".join(f"{value:g}" for value in values) + " |",
        "| --- | " + " | ".join("---:" for _ in values) + " |",
    ]
    for model, row in pivot.iterrows():
        lines.append(
            f"| {LABELS[model]} | " + " | ".join(f"{row[value]:.5f}" for value in values) + " |"
        )
    return "\n".join(lines)


def sensitivity_markdown(table: pd.DataFrame, summary: dict) -> str:
    """Report the two sensitivity slices and the P2 ranking at each lead."""
    p2 = table[table["policy"].eq("P2")]
    lines = [
        "## Planning-time sensitivity at ratio 10",
        "",
        _sensitivity_table(p2[p2["ratio"].eq(MAIN_RATIO)], "lead"),
        "",
    ]
    for cell in summary["sensitivity"]:
        if cell["ratio"] != MAIN_RATIO:
            continue
        order = " < ".join(" = ".join(LABELS[name] for name in tied) for tied in cell["order"])
        comparison = "changed" if cell["order_changed_from_main"] else "matched"
        lines.append(
            f"- At L = {cell['lead']}, {order}. The spread was {cell['spread']:.5f} "
            f"and the order {comparison} the L = 10 ranking."
        )
    lines += [
        "",
        "## Failure-cost sensitivity at L = 10",
        "",
        _sensitivity_table(p2[p2["lead"].eq(LEAD)], "ratio"),
        "",
        "The CSV includes all planning times and failure cost ratios, and the P4, P1 and P5 comparisons.",
    ]
    return "\n".join(lines)


def _secondary_markdown(table: pd.DataFrame) -> str:
    main = table[table["lead"].eq(LEAD) & table["ratio"].eq(MAIN_RATIO)]
    reference = main[main["model"].eq("reference")].set_index("policy")["cost_per_cycle"]
    lines = [
        "## P4 and reference policies at L = 10 and ratio 10",
        "",
        f"P1 (fixed schedule) cost {reference['P1']:.5f} per cycle. "
        f"P5 (oracle) cost {reference['P5']:.5f}.",
        "",
        "| Family | P4 cost/cycle [95% CI] | Failures | Fallback share |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in main[main["policy"].eq("P4")].itertuples(index=False):
        cost = _span(row.cost_per_cycle, row.cost_ci_low, row.cost_ci_high)
        lines.append(
            f"| {LABELS[row.model]} | {cost} | {row.failures} | {row.fallback_share:.1%} |"
        )
    return "\n".join(lines)


def _rho_label(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


def markdown(table: pd.DataFrame, summary: dict) -> str:
    """Write the research narrative from the same numbers exported in CSV and JSON."""
    correlations = summary["correlations"]
    lines = [
        "# ADR 022 · Cost-based model ranking",
        "",
        "## Primary comparison (P2, L = 10, failure cost ratio = 10)",
        "",
        primary_markdown(summary["primary"]),
        "",
        "Wasted life is the mean cycle count among planned maintenances. Dummy is a reference.",
        f"Across {correlations['families']} model families, cost rank Spearman was "
        f"{_rho_label(correlations['overall_rmse'])} with overall CV RMSE and "
        f"{_rho_label(correlations['near_failure_rmse'])} with the near-failure RMSE.",
        "",
        _secondary_markdown(table),
        "",
        sensitivity_markdown(table, summary),
        "",
        "## Runtime and reproduction",
        "",
    ]
    timing = summary["timings"]
    lines.append(
        f"Predictions took {timing['predictions']:.1f} s and simulation plus summary took "
        f"{timing['simulation_and_summary']:.1f} s."
    )
    for model, metrics in summary["reproduction"]["checks"].items():
        lines.append(
            f"- {LABELS[model]} had a maximum saved-cutoff gap of {metrics['max_abs_difference']:.6g} "
            f"cycles across {metrics['points']} points."
        )
    for model, folds in summary["reproduction"]["folds"].items():
        if folds:
            seconds = ", ".join(f"{fold['wall_seconds']:.1f}" for fold in folds)
            lines.append(f"- {LABELS[model]} fold runtimes in seconds were {seconds}.")
    lines.extend(
        f"- Skipped {LABELS[model]} ({reason})."
        for model, reason in summary["reproduction"]["skipped"].items()
    )
    for model in summary["day6_candidates"]:
        lines.append(f"- {LABELS[model]} is an observational Day 6 reselection candidate.")
    lines += [
        "",
        "## Limits",
        "",
        "The maintenance study uses one simulated subset and one repeat. The historical benchmark "
        "RMSE uses 15 folds. Intervals condition on the chosen thresholds and fitting runs. "
        "The stylized renewal costs and retrospective oracle bound describe the ADR 020 simulator.",
    ]
    return "\n".join(lines) + "\n"


def run_ranking(table: pd.DataFrame, scores: pd.DataFrame, meta: dict, out: Path) -> dict:
    """Run the full P2/P4 sensitivity grid and write ADR 022 reports."""
    start = perf_counter()
    models = [model for model in VARIANTS if f"pred_{model}" in table]
    if "gru" not in models:
        raise ValueError("The ADR 022 ranking needs the GRU reference")
    prepared = prepare_cycle_table(table, models)
    outcomes, choices = [], []
    for model in models:
        for lead in LEADS:
            rows, thresholds = crossfit_s1(
                prepared, model, lead=lead, include_interval_outcome=False
            )
            outcomes.append(rows.assign(lead=lead))
            choices.append(thresholds.assign(lead=lead))
        print(f"Simulated {LABELS[model]} at L = {', '.join(map(str, LEADS))}", flush=True)
    ranking = rank_outcomes(pd.concat(outcomes, ignore_index=True), scores)
    summary = study_summary(ranking)
    summary.update(
        settings={
            "lead_times": list(LEADS),
            "cost_ratios": list(RATIOS),
            "resamples": RESAMPLES,
            "seed": BOOTSTRAP_SEED,
        },
        reproduction=meta,
        timings={
            "predictions": meta["prediction_seconds"],
            "simulation_and_summary": perf_counter() - start,
        },
        sensitivity_cells=_records(ranking),
        thresholds=_records(pd.concat(choices, ignore_index=True)),
    )
    save_csv(out / "cost_ranking.csv", ranking)
    save_json(out / "cost_ranking.json", summary)
    (out / "cost_ranking.md").write_text(markdown(ranking, summary), encoding="utf-8")
    print(f"Wrote {out / 'cost_ranking.md'}", flush=True)
    return summary
