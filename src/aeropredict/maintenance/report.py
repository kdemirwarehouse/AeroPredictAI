"""Markdown tables for the ADR 020 maintenance results (reads ``maintenance_results.json``)."""

import pandas as pd

from aeropredict.maintenance.policies import POLICIES, POLICY_LABELS

MAIN_RATIO = "10"


def _num(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _with_ci(value: float | None, ci: list, digits: int = 4) -> str:
    if value is None or ci[0] is None:
        return _num(value, digits)
    return f"{value:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def main_table(entry: dict, ratio: str = MAIN_RATIO) -> list[str]:
    """Policy x model table of one scenario at one cost ratio."""
    lines = [
        "| Model | Policy | Cost per cycle [95% CI] | Failures | Wasted life, planned "
        "| Savings captured [95% CI] | Engines handed to P1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, ratios in entry["models"].items():
        cell = ratios[ratio]["policies"]
        for policy in POLICIES:
            m = cell[policy]
            lines.append(
                f"| {model} | {policy} {POLICY_LABELS[policy]} "
                f"| {_with_ci(m['cost_per_cycle'], m['cost_ci'])} "
                f"| {m['failures']} ({_percent(m['failure_rate'])}) "
                f"| {_num(m['wasted_mean_planned'], 1)} "
                f"| {_with_ci(m['savings'], m['savings_ci'], 2)} "
                f"| {_percent(m['fallback_share']) if policy == 'P4' else '-'} |"
            )
    return lines


def sensitivity_table(entry: dict, model: str) -> list[str]:
    """Cost per cycle and failure share against ``C_f / C_p`` for one model."""
    ratios = list(entry["models"][model])
    lines = [
        "| Policy | " + " | ".join(f"C_f/C_p = {r}" for r in ratios) + " |",
        "| --- | " + " | ".join("---:" for _ in ratios) + " |",
    ]
    for policy in POLICIES:
        cells = []
        for ratio in ratios:
            m = entry["models"][model][ratio]["policies"][policy]
            cells.append(f"{m['cost_per_cycle']:.4f} ({_percent(m['failure_rate'])})")
        lines.append(f"| {policy} {POLICY_LABELS[policy]} | " + " | ".join(cells) + " |")
    return lines


def paired_table(entry: dict, model: str, ratio: str = MAIN_RATIO) -> list[str]:
    """Paired cost-per-cycle differences of one model at one ratio."""
    paired = entry["models"][model][ratio]["paired"]
    lines = ["| Difference (first minus second) | Cost per cycle [95% CI] |", "| --- | ---: |"]
    for key, value in paired.items():
        lines.append(f"| {key} | {_with_ci(value['difference'], value['ci'])} |")
    return lines


def threshold_table(selections: pd.DataFrame, scenario: str, ratio: float) -> list[str]:
    """Chosen thresholds per model and target fold at one ratio."""
    part = selections[(selections["scenario"] == scenario) & (selections["ratio"] == ratio)]
    lines = [
        "| Model | Fold | T (P1) | tau (P2) | tau (P3, P4) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for (model, fold), block in part.groupby(["model", "fold"]):
        value = block.set_index("policy")["parameter"]
        lines.append(
            f"| {model} | {'all' if fold < 0 else int(fold)} | {int(value['P1'])} "
            f"| {int(value['P2'])} | {int(value['P3'])} |"
        )
    return lines


def results_markdown(results: dict, selections: pd.DataFrame) -> str:
    """Render the maintenance results as one Markdown document."""
    lines = ["# Maintenance decision simulator (ADR 020)", ""]
    s = results["settings"]
    lines += [
        f"Planning time L = {s['lead']} cycles, C_p = 1, main C_f = 10, T grid "
        f"{s['T_grid'][0]}-{s['T_grid'][1]} step {s['T_grid'][2]}, tau grid "
        f"{s['tau_grid'][0]}-{s['tau_grid'][1]} step {s['tau_grid'][2]}, warning rule "
        f"{s['warning_run']} consecutive cycles, {s['resamples']} engine bootstraps (seed "
        f"{s['seed']}). Cost per cycle is total cost over total cycles worked; savings captured "
        "is (P0 - policy) / (P0 - P5).",
        "",
    ]
    for scenario, entry in results["scenarios"].items():
        lines += [f"## {scenario} ({entry['engines']} engines), C_f / C_p = 10", ""]
        lines += main_table(entry) + [""]
        for model in entry["models"]:
            lines += [f"### {scenario} sensitivity to C_f / C_p, {model}", ""]
            lines += ["Cost per cycle (share of engines that fail).", ""]
            lines += sensitivity_table(entry, model) + [""]
        first = next(iter(entry["models"]))
        lines += [f"### {scenario} paired differences, C_f / C_p = 10, {first}", ""]
        lines += paired_table(entry, first) + [""]
        lines += [f"### {scenario} thresholds chosen at C_f / C_p = 10", ""]
        lines += threshold_table(selections, scenario, 10.0) + [""]
    for label, entry in results.get("clusters", {}).items():
        lines += [f"## {label} ({entry['engines']} engines), C_f / C_p = 10", ""]
        lines += main_table(entry) + [""]
    if results.get("skipped"):
        lines += ["## Skipped", ""] + [f"- {k}: {v}" for k, v in results["skipped"].items()]
        lines.append("")
    lines += ["## Cache checks", ""]
    for scenario, info in results.get("cache", {}).items():
        for model, check in info.get("checks", {}).items():
            lines.append(
                f"- {scenario} {model}: max |cache - reference| = "
                f"{check['max_abs_difference']:.2e} cycles over {check['points']} points"
            )
    lines += ["", "## Timings (seconds)", ""]
    lines += [f"- {k}: {v:.0f}" for k, v in results["timings"].items()]
    return "\n".join(lines) + "\n"
